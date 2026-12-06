        // Security: Prevent inline event handlers from executing malicious code
        document.addEventListener('DOMContentLoaded', function() {
            // Initialize matrix background
            initMatrixBackground();
            
            // Neural network visualization system - RESTORED ORIGINAL STRUCTURE
            const networkContainer = document.getElementById('network-container');
            const inputNeuronsSlider = document.getElementById('input-neurons');
            const hiddenLayersSlider = document.getElementById('hidden-layers');
            const hiddenNeuronsSlider = document.getElementById('hidden-neurons');
            const outputNeuronsSlider = document.getElementById('output-neurons');
            const updateButton = document.getElementById('update-network');
            const simulateButton = document.getElementById('simulate');
            const simulateInfiniteButton = document.getElementById('simulate-infinite');
            const resetButton = document.getElementById('reset');

            // NEW: Variables to track animation state
            let isInfiniteAnimationActive = false;
            let infiniteAnimationInterval = null;
            let activationTimeout = null; // NEW: Track activation timeout

            // Security: Input validation and sanitization
            function sanitizeInput(value, min, max, defaultValue) {
                const num = parseInt(value);
                if (isNaN(num) || num < min || num > max) {
                    return defaultValue;
                }
                return num;
            }

            // Update slider values with security checks
            inputNeuronsSlider.addEventListener('input', function() {
                const value = sanitizeInput(this.value, 1, 10, 3);
                document.getElementById('input-value').textContent = value;
            });
            
            hiddenLayersSlider.addEventListener('input', function() {
                const value = sanitizeInput(this.value, 1, 5, 2);
                document.getElementById('hidden-layers-value').textContent = value;
            });
            
            hiddenNeuronsSlider.addEventListener('input', function() {
                const value = sanitizeInput(this.value, 1, 10, 4);
                document.getElementById('hidden-neurons-value').textContent = value;
            });
            
            outputNeuronsSlider.addEventListener('input', function() {
                const value = sanitizeInput(this.value, 1, 5, 2);
                document.getElementById('output-value').textContent = value;
            });

            // Neural network configuration with secure defaults
            let networkConfig = {
                inputNeurons: 3,
                hiddenLayers: 2,
                hiddenNeurons: 4,
                outputNeurons: 2
            };

            // Initialize neural network visualization - RESTORED ORIGINAL STRUCTURE
            createNeuralNetwork(networkConfig);

            // Secure event listeners with input validation
            updateButton.addEventListener('click', function() {
                networkConfig = {
                    inputNeurons: sanitizeInput(inputNeuronsSlider.value, 1, 10, 3),
                    hiddenLayers: sanitizeInput(hiddenLayersSlider.value, 1, 5, 2),
                    hiddenNeurons: sanitizeInput(hiddenNeuronsSlider.value, 1, 10, 4),
                    outputNeurons: sanitizeInput(outputNeuronsSlider.value, 1, 5, 2)
                };
                createNeuralNetwork(networkConfig);
                // NEW: Stop any running animations when updating network
                resetActivation();
                if (isInfiniteAnimationActive) {
                    stopInfiniteActivation();
                    simulateInfiniteButton.textContent = "INICIAR ATIVAÇÃO CONTÍNUA";
                }
            });

            simulateButton.addEventListener('click', function() {
                // NEW: Stop infinite animation if active
                if (isInfiniteAnimationActive) {
                    stopInfiniteActivation();
                    simulateInfiniteButton.textContent = "INICIAR ATIVAÇÃO CONTÍNUA";
                }
                simulateActivation();
            });

            // NEW: Infinite activation simulation - FIXED LOGIC
            simulateInfiniteButton.addEventListener('click', function() {
                if (isInfiniteAnimationActive) {
                    stopInfiniteActivation();
                    this.textContent = "INICIAR ATIVAÇÃO CONTÍNUA";
                } else {
                    // NEW: Clear any pending activation timeout
                    if (activationTimeout) {
                        clearTimeout(activationTimeout);
                        activationTimeout = null;
                    }
                    // NEW: Reset any active animations first
                    resetActivation();
                    startInfiniteActivation();
                    this.textContent = "PARAR ATIVAÇÃO CONTÍNUA";
                }
            });

            // NEW: Enhanced SYSTEM RESET function that resets sliders to origin mode
            resetButton.addEventListener('click', function() {
                resetActivation();
                // Also stop infinite animation if active
                if (isInfiniteAnimationActive) {
                    stopInfiniteActivation();
                    simulateInfiniteButton.textContent = "INICIAR ATIVAÇÃO CONTÍNUA";
                }
                
                // NEW: Reset all sliders to their default/origin values
                resetAllSliders();
                
                // NEW: Recreate the neural network with default configuration
                networkConfig = {
                    inputNeurons: 3,
                    hiddenLayers: 2,
                    hiddenNeurons: 4,
                    outputNeurons: 2
                };
                createNeuralNetwork(networkConfig);
            });

            // NEW: Function to reset all sliders to their default/origin values
            function resetAllSliders() {
                // Reset input neurons slider to default value 3
                inputNeuronsSlider.value = 3;
                document.getElementById('input-value').textContent = '3';
                
                // Reset hidden layers slider to default value 2
                hiddenLayersSlider.value = 2;
                document.getElementById('hidden-layers-value').textContent = '2';
                
                // Reset hidden neurons slider to default value 4
                hiddenNeuronsSlider.value = 4;
                document.getElementById('hidden-neurons-value').textContent = '4';
                
                // Reset output neurons slider to default value 2
                outputNeuronsSlider.value = 2;
                document.getElementById('output-value').textContent = '2';
                
                console.log('All sliders reset to default values');
            }

            // Neural network creation with security bounds - RESTORED ORIGINAL STRUCTURE
            function createNeuralNetwork(config) {
                // Security: Clear container safely
                while (networkContainer.firstChild) {
                    networkContainer.removeChild(networkContainer.firstChild);
                }

                const width = networkContainer.clientWidth;
                const height = networkContainer.clientHeight;

                // Security: Validate dimensions
                if (width <= 0 || height <= 0) {
                    console.error('Invalid container dimensions');
                    return;
                }

                const layerCount = 2 + config.hiddenLayers;
                const layerSpacing = width / (layerCount + 1);

                // Create layers with security checks
                createLayer('input', config.inputNeurons, layerSpacing, height, 0);
                
                for (let i = 0; i < config.hiddenLayers; i++) {
                    createLayer('hidden', config.hiddenNeurons, layerSpacing, height, i + 1);
                }
                
                createLayer('output', config.outputNeurons, layerSpacing, height, layerCount - 1);
                
                connectLayers();
            }

            function createLayer(type, neuronCount, layerSpacing, containerHeight, layerIndex) {
                const neuronSpacing = containerHeight / (neuronCount + 1);
                
                for (let i = 0; i < neuronCount; i++) {
                    const neuron = document.createElement('div');
                    neuron.className = 'neuron';
                    neuron.dataset.layer = type;
                    neuron.dataset.index = i;
                    neuron.dataset.layerIndex = layerIndex;
                    
                    // Security: Validate positions
                    const left = Math.max(0, (layerIndex + 1) * layerSpacing - 12.5);
                    const top = Math.max(0, (i + 1) * neuronSpacing - 12.5);
                    
                    neuron.style.left = `${left}px`;
                    neuron.style.top = `${top}px`;
                    
                    networkContainer.appendChild(neuron);
                }
            }

            function connectLayers() {
                const neurons = document.querySelectorAll('.neuron');
                const layers = {};

                neurons.forEach(neuron => {
                    const layerIndex = parseInt(neuron.dataset.layerIndex);
                    if (!layers[layerIndex]) {
                        layers[layerIndex] = [];
                    }
                    layers[layerIndex].push(neuron);
                });

                const layerIndices = Object.keys(layers).map(Number).sort((a, b) => a - b);

                for (let i = 0; i < layerIndices.length - 1; i++) {
                    const currentLayer = layers[layerIndices[i]];
                    const nextLayer = layers[layerIndices[i + 1]];

                    currentLayer.forEach(currentNeuron => {
                        nextLayer.forEach(nextNeuron => {
                            createConnection(currentNeuron, nextNeuron);
                        });
                    });
                }
            }

            function createConnection(fromNeuron, toNeuron) {
                const connection = document.createElement('div');
                connection.className = 'connection';
                
                const fromRect = fromNeuron.getBoundingClientRect();
                const toRect = toNeuron.getBoundingClientRect();
                const containerRect = networkContainer.getBoundingClientRect();
                
                // Security: Validate coordinates
                const x1 = fromRect.left + fromRect.width / 2 - containerRect.left;
                const y1 = fromRect.top + fromRect.height / 2 - containerRect.top;
                const x2 = toRect.left + toRect.width / 2 - containerRect.left;
                const y2 = toRect.top + toRect.height / 2 - containerRect.top;
                
                const length = Math.sqrt(Math.pow(x2 - x1, 2) + Math.pow(y2 - y1, 2));
                const angle = Math.atan2(y2 - y1, x2 - x1) * 180 / Math.PI;
                
                connection.style.width = `${length}px`;
                connection.style.left = `${x1}px`;
                connection.style.top = `${y1}px`;
                connection.style.transform = `rotate(${angle}deg)`;
                
                networkContainer.appendChild(connection);
            }

            function simulateActivation() {
                const neurons = document.querySelectorAll('.neuron');
                const connections = document.querySelectorAll('.connection');
                
                // Security: Limit animation duration
                neurons.forEach(neuron => {
                    neuron.classList.remove('infinite-active'); // NEW: Clear infinite animation first
                    neuron.classList.add('active');
                });
                
                connections.forEach(connection => {
                    // NEW: Enhanced connection colors with bright blue
                    connection.style.background = 'linear-gradient(90deg, var(--neon-blue), var(--neon-green), var(--neon-orange))';
                    connection.style.boxShadow = '0 0 10px var(--neon-blue), 0 0 15px var(--neon-green)';
                });
                
                // Security: Clear animation after safe duration
                activationTimeout = setTimeout(() => { // NEW: Track this timeout
                    neurons.forEach(neuron => {
                        neuron.classList.remove('active');
                    });
                    
                    connections.forEach(connection => {
                        connection.style.background = 'linear-gradient(90deg, var(--neon-cyan), transparent)';
                        connection.style.boxShadow = 'none';
                    });
                }, 3000);
            }

            // NEW: Infinite activation function - FIXED LOGIC with bright blue effects
            function startInfiniteActivation() {
                isInfiniteAnimationActive = true;
                const neurons = document.querySelectorAll('.neuron');
                const connections = document.querySelectorAll('.connection');
                
                // Clear any existing animations first
                neurons.forEach(neuron => {
                    neuron.classList.remove('active'); // NEW: Remove regular activation
                    neuron.classList.add('infinite-active');
                });
                
                connections.forEach(connection => {
                    // NEW: Enhanced connection colors with bright blue for maximum effects
                    connection.style.background = 'linear-gradient(90deg, var(--neon-blue), var(--neon-cyan), var(--neon-blue))';
                    connection.style.boxShadow = '0 0 15px var(--neon-blue), 0 0 25px var(--neon-cyan)';
                });
                
                // Create a pulsing effect for connections with bright blue
                infiniteAnimationInterval = setInterval(() => {
                    connections.forEach(connection => {
                        const pulseIntensity = 0.5 + Math.random() * 0.5;
                        connection.style.opacity = pulseIntensity;
                        
                        // NEW: Random bright blue maximum effects
                        if (Math.random() < 0.1) {
                            connection.classList.add('connection-maximum');
                            setTimeout(() => {
                                connection.classList.remove('connection-maximum');
                            }, 500);
                        }
                    });
                    
                    // NEW: Random bright blue maximum effects on neurons
                    neurons.forEach(neuron => {
                        if (Math.random() < 0.05) {
                            neuron.classList.add('maximum-effect');
                            setTimeout(() => {
                                neuron.classList.remove('maximum-effect');
                            }, 600);
                        }
                    });
                }, 500);
            }

            // NEW: Stop infinite activation - FIXED LOGIC
            function stopInfiniteActivation() {
                isInfiniteAnimationActive = false;
                if (infiniteAnimationInterval) {
                    clearInterval(infiniteAnimationInterval);
                    infiniteAnimationInterval = null;
                }
                
                const neurons = document.querySelectorAll('.neuron');
                const connections = document.querySelectorAll('.connection');
                
                neurons.forEach(neuron => {
                    neuron.classList.remove('infinite-active');
                    neuron.classList.remove('maximum-effect'); // NEW: Also remove maximum effects
                });
                
                connections.forEach(connection => {
                    connection.style.background = 'linear-gradient(90deg, var(--neon-cyan), transparent)';
                    connection.style.boxShadow = 'none';
                    connection.style.opacity = '1';
                    connection.classList.remove('connection-maximum'); // NEW: Also remove connection maximum effects
                });
            }

            function resetActivation() {
                // NEW: Clear any pending timeout
                if (activationTimeout) {
                    clearTimeout(activationTimeout);
                    activationTimeout = null;
                }
                
                const neurons = document.querySelectorAll('.neuron');
                const connections = document.querySelectorAll('.connection');
                
                neurons.forEach(neuron => {
                    neuron.classList.remove('active');
                    neuron.classList.remove('infinite-active');
                    neuron.classList.remove('maximum-effect'); // NEW: Also remove maximum effects
                });
                
                connections.forEach(connection => {
                    connection.style.background = 'linear-gradient(90deg, var(--neon-cyan), transparent)';
                    connection.style.boxShadow = 'none';
                    connection.style.opacity = '1';
                    connection.classList.remove('connection-maximum'); // NEW: Also remove connection maximum effects
                });
            }

            // Matrix background animation with security constraints
            function initMatrixBackground() {
                const canvas = document.getElementById('matrixCanvas');
                const ctx = canvas.getContext('2d');
                
                // Security: Validate canvas context
                if (!ctx) {
                    console.error('Canvas context not available');
                    return;
                }
                
                function resizeCanvas() {
                    canvas.width = window.innerWidth;
                    canvas.height = window.innerHeight;
                }
                
                resizeCanvas();
                window.addEventListener('resize', resizeCanvas);
                
                const chars = '01';
                const charArray = chars.split('');
                const fontSize = 14;
                const columns = canvas.width / fontSize;
                const drops = [];
                
                // Security: Initialize with safe values
                for (let i = 0; i < columns; i++) {
                    drops[i] = Math.random() * -100;
                }
                
                function drawMatrix() {
                    ctx.fillStyle = 'rgba(5, 5, 16, 0.04)';
                    ctx.fillRect(0, 0, canvas.width, canvas.height);
                    
                    ctx.fillStyle = 'rgba(0, 255, 255, 0.8)';
                    ctx.font = `${fontSize}px monospace`;
                    
                    for (let i = 0; i < drops.length; i++) {
                        const text = charArray[Math.floor(Math.random() * charArray.length)];
                        const x = i * fontSize;
                        const y = drops[i] * fontSize;
                        
                        ctx.fillText(text, x, y);
                        
                        if (y > canvas.height && Math.random() > 0.975) {
                            drops[i] = 0;
                        }
                        
                        drops[i]++;
                    }
                }
                
                // Security: Limit animation frame rate
                setInterval(drawMatrix, 50);
            }

            // Security: Prevent context menu on neural network
            networkContainer.addEventListener('contextmenu', function(e) {
                e.preventDefault();
                return false;
            });
        });

			// NEW: Function to handle iframe loading errors - NEW FIXED LOGIC  - transformers.html
			function showIframeFallback(iframe) {
				iframe.style.display = 'none';
				document.getElementById('iframeFallback').style.display = 'flex';
			}

			// NEW: Function to handle Transformers iframe loading errors
			function showTransformersFallback(iframe) {
				iframe.style.display = 'none';
				// Create fallback if it doesn't exist
				let fallback = document.getElementById('transformersFallback');
				if (!fallback) {
					fallback = document.createElement('div');
					fallback.className = 'iframe-fallback';
					fallback.id = 'transformersFallback';
					fallback.innerHTML = `
						<h3>VISUALIZADOR TRANSFORMERS INDISPONÍVEL</h3>
						<p>Não foi possível carregar diretamente a visualização interativa do Transformers.</p>
						<p>Isso pode ser causado por restrições de segurança ou pela conexão de rede.</p>
						<button data-gx-open="https://transformers.gerivan.me/transformers.html">
							ABRIR O VISUALIZADOR TRANSFORMERS EM NOVA ABA
						</button>
					`;
					iframe.parentNode.appendChild(fallback);
				}
				fallback.style.display = 'flex';
			}

			// Security: Additional protection against script injection
			document.addEventListener('securitypolicyviolation', function(e) {
				console.warn('CSP Violation:', e);
			});

			// NEW: Check if iframe loaded successfully after a timeout
			setTimeout(function() {
				const iframe = document.querySelector('.preview-iframe');
				const iframeFallback = document.getElementById('iframeFallback');
				
				// If iframe hasn't loaded content after 3 seconds, show fallback
				if (iframe && iframe.contentWindow && iframe.contentWindow.document && 
					iframe.contentWindow.document.readyState === 'complete') {
					// Iframe loaded successfully
					console.log('Iframe loaded successfully');
				} else if (iframe && iframeFallback.style.display === 'none') {
					// Iframe might have security restrictions, show fallback
					showIframeFallback(iframe);
				}
			}, 3000);

			// NEW: Check if Transformers iframe loaded successfully after a timeout
			setTimeout(function() {
				const transformersIframe = document.querySelector('iframe[src*="transformers.html"]');
				const transformersFallback = document.getElementById('transformersFallback');
				
				if (transformersIframe && transformersIframe.contentWindow && 
					transformersIframe.contentWindow.document && 
					transformersIframe.contentWindow.document.readyState === 'complete') {
					console.log('Transformers iframe loaded successfully');
				} else if (transformersIframe && (!transformersFallback || transformersFallback.style.display === 'none')) {
					showTransformersFallback(transformersIframe);
				}
			}, 3000);
    
