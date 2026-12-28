// Runs before the app's own code. If the app fails to start, the window says
// so instead of staying blank (the host shows the window after a few seconds
// either way), so the error can be reported. Once React has mounted (the
// #boot placeholder is gone), errors are the app's to show.
(function () {
  function report(text) {
    var boot = document.getElementById("boot");
    if (!boot) return;
    boot.innerHTML = "";
    var title = document.createElement("p");
    title.textContent = "FrameScale AI couldn't start.";
    title.style.cssText = "font-size:15px;font-weight:600;margin:0 0 8px";
    var detail = document.createElement("pre");
    detail.textContent = text;
    detail.style.cssText = "white-space:pre-wrap;font:12px ui-monospace,Menlo,monospace;color:#f87171;margin:0 0 12px;user-select:text;-webkit-user-select:text";
    var help = document.createElement("p");
    help.textContent = "Please report this, with the message above, at github.com/seldin-puce/framescale/issues";
    help.style.cssText = "font-size:12px;color:#94a3b8;margin:0";
    boot.append(title, detail, help);
  }
  window.addEventListener(
    "error",
    function (e) {
      var t = e.target;
      if (t && t !== window && t.tagName === "SCRIPT") report("Could not load " + (t.src || "a script"));
      else report(e.message || String(e.error || "unknown error"));
    },
    true,
  );
  window.addEventListener("unhandledrejection", function (e) {
    report(e.reason && e.reason.stack ? e.reason.stack : String(e.reason));
  });
})();
