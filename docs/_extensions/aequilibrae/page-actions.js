// Docs page furniture: breadcrumbs above the title on desktop, page actions under the table of contents
(function () {
  var main = document.querySelector("main.content");

  // Quarto only shows its breadcrumbs in the mobile bar, and for a flat sidebar they hold the page alone.
  // Copy them above the title, led by the section: the navbar link for the current top-level folder.
  var crumbs = document.querySelector(".quarto-page-breadcrumbs");
  var title = document.getElementById("title-block-header");
  if (crumbs && title) {
    var copy = crumbs.cloneNode(true);
    copy.className = "ae-crumbs";
    var list = copy.querySelector("ol");
    var site = new URL(document.querySelector("meta[name='quarto:offset']").content, location).pathname;
    document.querySelectorAll(".navbar-nav a.nav-link").forEach(function (a) {
      var dir = new URL(a.href).pathname.replace(/[^/]*$/, "");
      if (a.getAttribute("href")[0] !== "#" && dir !== site && location.pathname.indexOf(dir) === 0 && a.textContent.trim() !== list.lastElementChild.textContent.trim()) {
        var li = document.createElement("li");
        li.className = "breadcrumb-item";
        li.innerHTML = '<a href="' + a.getAttribute("href") + '"></a>';
        li.firstChild.textContent = a.textContent.trim();
        list.insertBefore(li, list.firstChild);
      }
    });
    title.parentNode.insertBefore(copy, title);
  }

  // Page actions: under the table of contents when there is one, otherwise they stay at the end of the page
  var actions = document.querySelector(".ae-page-actions");
  var toc = document.querySelector("#quarto-margin-sidebar nav[role=doc-toc]");
  if (actions) {
    var report = actions.querySelector(".ae-report");
    report.href += "&body=" + encodeURIComponent("Page: " + location.href.split("#")[0]);
    if (toc) toc.appendChild(actions);
  }
})();
