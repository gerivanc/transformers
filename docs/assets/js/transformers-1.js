    // Block F12, Ctrl+U, Ctrl+S, Ctrl+Shift+I, etc.
    document.onkeydown = function(e) {
      if (
        e.keyCode == 123 || // F12
        (e.ctrlKey && e.shiftKey && (e.keyCode == 'I'.charCodeAt(0) || e.keyCode == 'C'.charCodeAt(0))) ||
        (e.ctrlKey && e.keyCode == 'U'.charCodeAt(0)) ||
        (e.ctrlKey && e.keyCode == 'S'.charCodeAt(0))
      ) {
        e.preventDefault();
        return false;
      }
    };

    // Block context menu
    document.addEventListener('contextmenu', e => e.preventDefault());

    // Block selection
    document.onselectstart = () => false;
  
