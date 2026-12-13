// "Copy text" button: copies the text of the element named in data-copy to the
// clipboard and briefly shows "Copied". Screen readers hear "Text copied".
(function () {
  document.querySelectorAll("[data-copy]:not([data-ready])").forEach(function (button) {
    button.dataset.ready = "1";
    var label = button.querySelector(".copy-label");
    var status = button.closest("section").querySelector("[data-copy-status]");

    function showCopied() {
      label.textContent = "Copied";
      button.classList.add("is-done");
      status.textContent = "Text copied to clipboard";
      setTimeout(function () {
        label.textContent = "Copy text";
        button.classList.remove("is-done");
        status.textContent = "";
      }, 2000);
    }

    // Older method, used when the page is not opened via localhost/https.
    function copyWithTextarea(text) {
      var area = document.createElement("textarea");
      area.value = text;
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try { document.execCommand("copy"); showCopied(); } catch (e) { /* ignore */ }
      area.remove();
    }

    button.addEventListener("click", function () {
      var target = document.getElementById(button.dataset.copy);
      var text = target ? target.innerText : "";
      if (navigator.clipboard && window.isSecureContext) {
        navigator.clipboard.writeText(text).then(showCopied, function () { copyWithTextarea(text); });
      } else {
        copyWithTextarea(text);
      }
    });
  });
})();
