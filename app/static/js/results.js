// "Copy link" for saved results pages.
(function () {
  "use strict";
  var btn = document.getElementById("copy-link-btn");
  var status = document.getElementById("copy-status");
  if (!btn) return;
  btn.addEventListener("click", function () {
    var url = window.location.href;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(url).then(
        function () { status.textContent = "Link copied"; },
        function () { status.textContent = url; }
      );
    } else {
      status.textContent = url;
    }
  });
})();
