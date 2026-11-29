// Live updates: the server pushes whole HTML fragments, keyed by element id,
// over Server-Sent Events. Each fragment replaces the element with that id.
(() => {
  const FRAGMENTS = ["tally", "camera", "readout", "activity", "avatar-status", "virtual-camera"];
  const offline = () => document.getElementById("offline");

  function swap(id, html) {
    const current = document.getElementById(id);
    if (!current) return;
    const template = document.createElement("template");
    template.innerHTML = html.trim();
    const next = template.content.firstElementChild;
    if (!next) return;

    // Keep keyboard focus on the same control after the swap.
    const focused = document.activeElement;
    const focusedId = focused && current.contains(focused) ? focused.id : null;

    current.replaceWith(next);
    if (window.htmx) htmx.process(next);
    if (focusedId) document.getElementById(focusedId)?.focus();
  }

  const source = new EventSource("/events");
  for (const id of FRAGMENTS) {
    source.addEventListener(id, (event) => swap(id, event.data));
  }
  source.addEventListener("open", () => offline()?.setAttribute("hidden", ""));
  source.addEventListener("error", () => offline()?.removeAttribute("hidden"));
})();

// Tabs. Only the visible tab streams video, and face tracking runs only while
// the Avatar tab is open.
(() => {
  const tabs = [...document.querySelectorAll('[role="tab"]')];
  if (!tabs.length) return;

  function show(name, moveFocus = false) {
    for (const tab of tabs) {
      const selected = tab.dataset.tab === name;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
      if (selected && moveFocus) tab.focus();
      const panel = document.getElementById(tab.getAttribute("aria-controls"));
      panel.hidden = !selected;
      for (const img of panel.querySelectorAll("img[data-src]")) {
        if (selected) img.src = img.dataset.src;
        else img.removeAttribute("src"); // closes the stream
      }
    }
    window.EyeCatcherAvatar?.activate(name === "avatar");
    history.replaceState(null, "", name === "avatar" ? "#avatar" : location.pathname);
  }

  for (const tab of tabs) {
    tab.addEventListener("click", () => show(tab.dataset.tab));
    tab.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (!step) return;
      event.preventDefault();
      const next = tabs[(tabs.indexOf(tab) + step + tabs.length) % tabs.length];
      show(next.dataset.tab, true);
    });
  }
  show(location.hash === "#avatar" ? "avatar" : "gestures");
})();

// Slider readouts ("1.0×") follow the slider while it moves.
document.addEventListener("input", (event) => {
  const input = event.target;
  if (input.type !== "range") return;
  const label = document.querySelector(`.slider-value[data-for="${input.id}"]`);
  if (label) label.textContent = `${Number(input.value).toFixed(1)}×`;
});
