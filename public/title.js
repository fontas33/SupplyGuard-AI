const pageTitle = "SupplyGuard-AI";

function keepPageTitle() {
  if (document.title !== pageTitle) {
    document.title = pageTitle;
  }
}

keepPageTitle();
new MutationObserver(keepPageTitle).observe(document.head, {
  childList: true,
  subtree: true,
  characterData: true,
});
