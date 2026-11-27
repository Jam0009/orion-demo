/* Expand/collapse pillar panel — zero Dash overhead, pure event delegation */
document.addEventListener('click', function (e) {
    var btn = e.target.closest('[id]');
    if (!btn || !btn.id || btn.id.indexOf('scr-xbtn-') !== 0) return;
    var ticker = btn.id.slice(9);
    var panel  = document.getElementById('scr-xpnl-' + ticker);
    if (!panel) return;
    var hidden = panel.style.display === 'none' || panel.style.display === '';
    panel.style.display = hidden ? 'flex' : 'none';
    btn.textContent    = hidden ? '▲' : '▼';
});

/* ── Screener search — client-side instant filter ── */
function _applyScreenerSearch(q) {
    /* Each row wrapper contains main_row (which has scr-xbtn-TK) + expand panel.
       We find all expand buttons to locate the row wrappers without touching data-* attrs. */
    document.querySelectorAll('[id^="scr-xbtn-"]').forEach(function (btn) {
        var tk      = btn.id.slice(9).toLowerCase();          /* "scr-xbtn-AAPL" → "aapl" */
        var wrapper = btn.parentElement && btn.parentElement.parentElement;
        if (!wrapper) return;
        var text    = wrapper.textContent.toLowerCase();
        wrapper.style.display = (!q || tk.indexOf(q) !== -1 || text.indexOf(q) !== -1) ? '' : 'none';
    });
}

/* Input handler — delegates from document so survives Dash re-renders */
document.addEventListener('input', function (e) {
    if (!e.target || e.target.id !== 'screener-search-input') return;
    _applyScreenerSearch(e.target.value.toLowerCase().trim());
});

/* Re-apply active filter after Dash updates #screener-table (polling ~3s) */
(function () {
    var observer = new MutationObserver(function () {
        var inp = document.getElementById('screener-search-input');
        if (inp && inp.value) {
            _applyScreenerSearch(inp.value.toLowerCase().trim());
        }
    });
    function _attach() {
        var table = document.getElementById('screener-table');
        if (table) {
            observer.observe(table, { childList: true, subtree: false });
        } else {
            setTimeout(_attach, 500);
        }
    }
    _attach();
}());
