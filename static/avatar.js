// Draws the avatar: the uploaded picture as a triangle mesh whose corners move
// to the positions the server streams (one float32 x,y pair per vertex).
// With "Keep the background still", the picture comes in two layers: a still
// background plate, and the person (transparent elsewhere) warped on top.
(() => {
  const canvas = document.getElementById("avatar-canvas");
  if (!canvas) return;
  const empty = document.getElementById("avatar-empty");
  const stage = canvas.closest(".avatar-stage");

  // The frame takes the picture's shape; any space left over (very tall
  // pictures, the frame's border) shows a blurred copy of the background.
  function setBackdrop(url) {
    stage.classList.toggle("has-avatar", Boolean(url));
    if (url) stage.style.setProperty("--avatar-backdrop", `url("${url}")`);
    else stage.style.removeProperty("--avatar-backdrop");
  }
  const wireframe = document.getElementById("avatar-wireframe");
  const separate = document.getElementById("avatar-separate");
  const MOUTH_COLOR = [0.17, 0.05, 0.08, 1]; // inside of the mouth, behind the lips
  const WIRE_COLOR = [0.35, 0.85, 0.55, 1];

  const gl = canvas.getContext("webgl", { alpha: true, premultipliedAlpha: true, antialias: true });
  if (!gl) {
    empty.textContent = "The avatar can't be drawn here: this window doesn't support WebGL.";
    window.EyeCatcherAvatar = { activate() {} };
    return;
  }

  const program = (() => {
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    const p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, `
      attribute vec2 a_pos;
      attribute vec2 a_uv;
      uniform vec2 u_size;
      varying vec2 v_uv;
      void main() {
        vec2 clip = a_pos / u_size * 2.0 - 1.0;
        gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
        v_uv = a_uv;
      }`));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, `
      precision mediump float;
      uniform sampler2D u_texture;
      uniform vec4 u_color;
      uniform bool u_solid;
      varying vec2 v_uv;
      void main() {
        gl_FragColor = u_solid ? u_color : texture2D(u_texture, v_uv);
      }`));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    return p;
  })();
  const loc = {
    pos: gl.getAttribLocation(program, "a_pos"),
    uv: gl.getAttribLocation(program, "a_uv"),
    size: gl.getUniformLocation(program, "u_size"),
    color: gl.getUniformLocation(program, "u_color"),
    solid: gl.getUniformLocation(program, "u_solid"),
  };
  const buffers = {
    pos: gl.createBuffer(),
    uv: gl.createBuffer(),
    triangles: gl.createBuffer(),
    mouth: gl.createBuffer(),
    lines: gl.createBuffer(),
    quadPos: gl.createBuffer(),
    quadUv: gl.createBuffer(),
  };
  const textures = {
    original: gl.createTexture(),
    person: gl.createTexture(),
    background: gl.createTexture(),
  };
  gl.bindBuffer(gl.ARRAY_BUFFER, buffers.quadUv);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 0, 1, 1, 1]), gl.STATIC_DRAW);

  let mesh = null; // { version, width, height, triangleCount, mouthCount, lineCount, mouthOpen, layers }
  let positions = null; // Float32Array of x,y per vertex
  let dirty = false;
  let loading = null;
  let source = null;
  let active = false;

  function edgesOf(triangles) {
    const seen = new Set();
    const lines = [];
    for (let i = 0; i < triangles.length; i += 3) {
      for (const [a, b] of [[0, 1], [1, 2], [2, 0]]) {
        const p = triangles[i + a], q = triangles[i + b];
        const key = p < q ? p * 65536 + q : q * 65536 + p;
        if (!seen.has(key)) { seen.add(key); lines.push(p, q); }
      }
    }
    return lines;
  }

  function upload(texture, image) {
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  }

  function loadImage(url) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("The avatar picture didn't load."));
      image.src = url;
    });
  }

  async function loadMesh() {
    const response = await fetch("/avatar/mesh", { cache: "no-store" });
    const data = await response.json();
    if (!data.hasAvatar) {
      mesh = null;
      empty.hidden = false;
      canvas.hidden = true;
      setBackdrop(null);
      return;
    }
    const layers = data.layers ? ["original", "person", "background"] : ["original"];
    const images = await Promise.all(
      layers.map((layer) => loadImage(`/avatar/image/${layer}?v=${data.version}`))
    );
    layers.forEach((layer, i) => upload(textures[layer], images[i]));

    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.quadPos);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([0, 0, data.width, 0, 0, data.height, data.width, data.height]),
      gl.STATIC_DRAW
    );

    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.uv);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data.uv), gl.STATIC_DRAW);
    positions = new Float32Array(data.neutral);
    gl.bindBuffer(gl.ARRAY_BUFFER, buffers.pos);
    gl.bufferData(gl.ARRAY_BUFFER, positions, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.triangles);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(data.triangles), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.mouth);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(data.mouth), gl.STATIC_DRAW);
    const lines = edgesOf(data.triangles);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.lines);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(lines), gl.STATIC_DRAW);

    canvas.width = data.width;
    canvas.height = data.height;
    mesh = {
      version: data.version,
      width: data.width,
      height: data.height,
      triangleCount: data.triangles.length,
      mouthCount: data.mouth.length,
      lineCount: lines.length,
      mouthOpen: data.mouthOpen,
      layers: Boolean(data.layers),
    };
    dirty = false;
    empty.hidden = true;
    canvas.hidden = false;
    setBackdrop(`/avatar/image/${data.layers ? "background" : "original"}?v=${data.version}`);
  }

  function reload() {
    if (!loading) {
      loading = loadMesh()
        .catch((error) => { empty.textContent = error.message; empty.hidden = false; })
        .finally(() => { loading = null; });
    }
    return loading;
  }

  function onPoints(event) {
    const split = event.data.indexOf(":");
    const version = Number(event.data.slice(0, split));
    if (!mesh || version !== mesh.version) { reload(); return; }
    const bytes = Uint8Array.from(atob(event.data.slice(split + 1)), (c) => c.charCodeAt(0));
    const next = new Float32Array(bytes.buffer);
    if (next.length === positions.length) { positions.set(next); dirty = true; }
  }

  function bindAttributes(positionBuffer, uvBuffer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, positionBuffer);
    gl.enableVertexAttribArray(loc.pos);
    gl.vertexAttribPointer(loc.pos, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, uvBuffer);
    gl.enableVertexAttribArray(loc.uv);
    gl.vertexAttribPointer(loc.uv, 2, gl.FLOAT, false, 0, 0);
  }

  function draw() {
    requestAnimationFrame(draw);
    if (!active || !mesh) return;
    if (dirty) {
      gl.bindBuffer(gl.ARRAY_BUFFER, buffers.pos);
      gl.bufferSubData(gl.ARRAY_BUFFER, 0, positions);
      dirty = false;
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(program);
    gl.uniform2f(loc.size, mesh.width, mesh.height);
    gl.activeTexture(gl.TEXTURE0);
    const layered = mesh.layers && (!separate || separate.checked);

    if (layered) {
      // The still background plate, drawn as one unwarped rectangle.
      gl.uniform1i(loc.solid, 0);
      gl.bindTexture(gl.TEXTURE_2D, textures.background);
      bindAttributes(buffers.quadPos, buffers.quadUv);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    bindAttributes(buffers.pos, buffers.uv);

    if (!mesh.mouthOpen) {
      // The picture's mouth is closed, so the mesh has a hole there; fill it dark.
      gl.uniform1i(loc.solid, 1);
      gl.uniform4fv(loc.color, MOUTH_COLOR);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.mouth);
      gl.drawElements(gl.TRIANGLE_FAN, mesh.mouthCount, gl.UNSIGNED_SHORT, 0);
    }
    gl.uniform1i(loc.solid, 0);
    gl.bindTexture(gl.TEXTURE_2D, layered ? textures.person : textures.original);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.triangles);
    gl.drawElements(gl.TRIANGLES, mesh.triangleCount, gl.UNSIGNED_SHORT, 0);

    if (wireframe && wireframe.checked) {
      gl.uniform1i(loc.solid, 1);
      gl.uniform4fv(loc.color, WIRE_COLOR);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buffers.lines);
      gl.drawElements(gl.LINES, mesh.lineCount, gl.UNSIGNED_SHORT, 0);
    }
  }

  function activate(on) {
    active = on;
    if (on) {
      reload();
      if (!source) {
        source = new EventSource("/avatar/stream");
        source.addEventListener("points", onPoints);
      }
    } else if (source) {
      source.close(); // stops face tracking on the server
      source = null;
    }
  }

  window.EyeCatcherAvatar = { activate };
  requestAnimationFrame(draw);
})();
