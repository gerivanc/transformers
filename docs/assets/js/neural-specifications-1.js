        // Performance Indicators Animation
        document.addEventListener('DOMContentLoaded', function() {
            const indicators = document.querySelectorAll('.indicator-fill');
            
            // Animate indicator bars on scroll into view
            const observer = new IntersectionObserver((entries) => {
                entries.forEach(entry => {
                    if (entry.isIntersecting) {
                        const fill = entry.target;
                        const value = fill.getAttribute('data-value');
                        fill.style.width = value + '%';
                    }
                });
            }, { threshold: 0.5 });

            indicators.forEach(indicator => {
                observer.observe(indicator);
            });

            // Mobile touch optimizations
            if ('ontouchstart' in window) {
                document.body.classList.add('touch-device');
                
                // Add touch feedback for spec items
                const specItems = document.querySelectorAll('.spec-item');
                specItems.forEach(item => {
                    item.addEventListener('touchstart', function() {
                        this.style.transform = 'scale(0.98)';
                    });
                    
                    item.addEventListener('touchend', function() {
                        this.style.transform = 'scale(1)';
                    });
                });
            }

            // Performance monitoring for mobile devices
            function checkPerformance() {
                const isMobile = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
                
                if (isMobile) {
                    // Adjust animations for mobile performance
                    document.documentElement.style.setProperty('--animation-speed', '1.2s');
                }
            }

            checkPerformance();
        });

        // Real-time performance updates
        function updatePerformanceMetrics() {
            const metrics = {
                rendering: Math.min(88 + Math.random() * 10, 95),
                memory: Math.min(92 + Math.random() * 5, 97),
                animation: Math.min(85 + Math.random() * 12, 94),
                mobile: 95 // Static high value for mobile optimization
            };

            Object.keys(metrics).forEach((metric, index) => {
                const fill = document.querySelectorAll('.indicator-fill')[index];
                if (fill) {
                    const currentValue = parseInt(fill.getAttribute('data-value'));
                    const newValue = Math.round(metrics[metric]);
                    
                    // Smooth transition
                    fill.style.transition = 'width 1s ease-in-out';
                    fill.style.width = newValue + '%';
                    fill.setAttribute('data-value', newValue);
                    
                    // Update displayed value
                    const valueDisplay = fill.parentElement.nextElementSibling;
                    if (valueDisplay) {
                        valueDisplay.textContent = newValue + '%';
                    }
                }
            });
        }

        // Update metrics every 5 seconds
        setInterval(updatePerformanceMetrics, 5000);

        // Protection Scripts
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
    
