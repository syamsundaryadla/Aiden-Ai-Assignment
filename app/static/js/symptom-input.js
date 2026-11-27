// Progressive enhancement for the symptom form: turns typed symptoms into
// removable chips and validates on the client before submitting.
// Without JavaScript the plain text field still works (comma-separated).
(function () {
  "use strict";

  var EMPTY_MESSAGE = "Please enter at least one symptom";
  var MAX_SYMPTOMS = 20;

  var form = document.getElementById("symptom-form");
  var input = document.getElementById("symptom-input");
  var chipList = document.getElementById("chip-list");
  var chipField = document.getElementById("chip-field");
  var errorBox = document.getElementById("form-error");
  var errorMessage = document.getElementById("form-error-message");
  var submitBtn = document.getElementById("submit-btn");
  var suggestions = Array.prototype.map.call(
    document.querySelectorAll("#symptom-suggestions option"),
    function (o) { return o.value.toLowerCase(); }
  );

  var symptoms = [];

  function showError(message) {
    errorMessage.textContent = message;
    var detail = errorBox.querySelector(".alert-detail");
    if (detail) detail.remove();
    errorBox.hidden = false;
    input.setAttribute("aria-invalid", "true");
  }

  function clearError() {
    errorBox.hidden = true;
    input.removeAttribute("aria-invalid");
  }

  function render() {
    chipList.textContent = "";
    symptoms.forEach(function (s, i) {
      var li = document.createElement("li");
      li.className = "chip";
      li.textContent = s; // textContent, never innerHTML: user input is not trusted

      var remove = document.createElement("button");
      remove.type = "button";
      remove.className = "chip-remove";
      remove.setAttribute("aria-label", "Remove " + s);
      remove.textContent = "×";
      remove.addEventListener("click", function () {
        symptoms.splice(i, 1);
        render();
        input.focus();
      });
      li.appendChild(remove);

      var hidden = document.createElement("input");
      hidden.type = "hidden";
      hidden.name = "symptoms";
      hidden.value = s;
      li.appendChild(hidden);

      chipList.appendChild(li);
    });
  }

  function addSymptoms(text, keepError) {
    text.split(/[,;\n]/).forEach(function (part) {
      var s = part.trim().replace(/\s+/g, " ");
      if (!s) return;
      var exists = symptoms.some(function (x) { return x.toLowerCase() === s.toLowerCase(); });
      if (exists) return;
      if (symptoms.length >= MAX_SYMPTOMS) {
        showError("Please enter no more than " + MAX_SYMPTOMS + " symptoms");
        return;
      }
      symptoms.push(s);
      if (!keepError) clearError();
    });
    render();
  }

  // Turn any text pre-filled by the server (after an error) into chips,
  // keeping the server's error message visible.
  if (input.value.trim()) {
    addSymptoms(input.value, true);
    input.value = "";
  }

  input.addEventListener("keydown", function (e) {
    if (e.key === "Enter" || e.key === ",") {
      if (input.value.trim()) {
        e.preventDefault();
        addSymptoms(input.value);
        input.value = "";
      } else if (e.key === ",") {
        e.preventDefault();
      }
      // Enter on an empty box falls through and submits the form.
    } else if (e.key === "Backspace" && !input.value && symptoms.length) {
      symptoms.pop();
      render();
    }
  });

  input.addEventListener("input", clearError);

  // Picking an option from the <datalist> fires "change" with the full label.
  input.addEventListener("change", function () {
    var v = input.value.trim();
    if (v && suggestions.indexOf(v.toLowerCase()) !== -1) {
      addSymptoms(v);
      input.value = "";
    }
  });

  chipField.addEventListener("click", function (e) {
    if (e.target === chipField || e.target === chipList) input.focus();
  });

  document.querySelectorAll(".quick-chip").forEach(function (btn) {
    btn.addEventListener("click", function () {
      addSymptoms(btn.getAttribute("data-symptom"));
      input.focus();
    });
  });

  document.getElementById("clear-btn").addEventListener("click", function () {
    symptoms = [];
    input.value = "";
    render();
    clearError();
    input.focus();
  });

  form.addEventListener("submit", function (e) {
    // Text still in the box counts: it's submitted as `symptoms_text`.
    if (symptoms.length === 0 && !input.value.trim()) {
      e.preventDefault();
      showError(EMPTY_MESSAGE);
      input.focus();
      return;
    }
    submitBtn.disabled = true;
    submitBtn.textContent = "Analysing…";
  });

  // Re-enable the button if the user navigates back to this page.
  window.addEventListener("pageshow", function () {
    submitBtn.disabled = false;
    submitBtn.textContent = "Check symptoms";
  });
})();
