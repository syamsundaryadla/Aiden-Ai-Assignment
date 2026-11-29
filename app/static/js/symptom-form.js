// Client-side niceties for the symptom form. The server repeats the same
// validation, so the form also works with JavaScript disabled.
(function () {
  "use strict";

  var form = document.getElementById("symptom-form");
  var input = document.getElementById("symptom-input");
  var errorBox = document.getElementById("form-error");
  var errorMessage = document.getElementById("form-error-message");

  // Instant feedback instead of a round trip for an empty form.
  form.addEventListener("submit", function (e) {
    if (!input.value.replace(/[\s,;]/g, "")) {
      e.preventDefault();
      errorMessage.textContent = "Please enter at least one symptom";
      var detail = errorBox.querySelector(".alert-detail");
      if (detail) detail.remove();
      errorBox.hidden = false;
      input.focus();
    }
  });

  // "+ Fever" buttons append to the comma-separated list.
  document.querySelectorAll(".quick-chip").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var current = input.value.replace(/[\s,]+$/, "");
      input.value = (current ? current + ", " : "") + btn.dataset.symptom;
      errorBox.hidden = true;
      input.focus();
    });
  });
})();
