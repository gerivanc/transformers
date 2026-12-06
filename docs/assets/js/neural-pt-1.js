        // Neural Network Visualization
        const canvas = document.getElementById('networkCanvas');
        const ctx = canvas.getContext('2d');
        
        // Set canvas to full window size
        function resizeCanvas() {
            canvas.width = window.innerWidth;
            canvas.height = window.innerHeight;
        }
        
        window.addEventListener('resize', resizeCanvas);
        resizeCanvas();
        
        // Mode management
        let currentMode = 'cyber'; // 'cyber' or 'complex'
        
        // Node class for neural network visualization
        class Node {
            constructor(x, y, radius, color, mode) {
                this.x = x;
                this.y = y;
                this.radius = radius;
                this.baseRadius = radius;
                this.color = color;
                this.pulseOffset = Math.random() * Math.PI * 2;
                this.pulsePhase = 0;
                this.mode = mode;
                // Add properties for touch interaction
                this.isDragging = false;
                this.dragOffsetX = 0;
                this.dragOffsetY = 0;
            }
            
            // Update node properties for animation
            update(pulseSpeed) {
                this.pulsePhase += 0.01 * pulseSpeed * (this.mode === 'cyber' ? 1.5 : 1);
                this.radius = this.baseRadius + Math.sin(this.pulsePhase + this.pulseOffset) * 
                    (this.mode === 'cyber' ? 3 : 2);
            }
            
            // Draw node on canvas
            draw(ctx) {
                // Complex mode has glow effects
                if (this.mode === 'complex') {
                    // Draw glow effect
                    ctx.beginPath();
                    ctx.arc(this.x, this.y, this.radius * 2, 0, Math.PI * 2);
                    const gradient = ctx.createRadialGradient(
                        this.x, this.y, this.radius,
                        this.x, this.y, this.radius * 2
                    );
                    
                    if (this.color === 'green') {
                        gradient.addColorStop(0, 'rgba(57, 255, 20, 0.8)');
                        gradient.addColorStop(1, 'rgba(57, 255, 20, 0)');
                    } else if (this.color === 'cyan') {
                        gradient.addColorStop(0, 'rgba(0, 255, 255, 0.8)');
                        gradient.addColorStop(1, 'rgba(0, 255, 255, 0)');
                    } else if (this.color === 'orange') {
                        gradient.addColorStop(0, 'rgba(255, 100, 0, 0.8)');
                        gradient.addColorStop(1, 'rgba(255, 100, 0, 0)');
                    } else {
                        gradient.addColorStop(0, 'rgba(255, 0, 0, 0.8)');
                        gradient.addColorStop(1, 'rgba(255, 0, 0, 0)');
                    }
                    
                    ctx.fillStyle = gradient;
                    ctx.fill();
                    
                    // Draw inner glow for complex mode
                    ctx.beginPath();
                    ctx.arc(this.x, this.y, this.radius * 0.5, 0, Math.PI * 2);
                    ctx.fillStyle = 'rgba(255, 255, 255, 0.7)';
                    ctx.fill();
                }
                
                // Draw node
                ctx.beginPath();
                ctx.arc(this.x, this.y, this.radius, 0, Math.PI * 2);
                
                // Set color based on node type
                if (this.color === 'green') {
                    ctx.fillStyle = '#39ff14';
                } else if (this.color === 'cyan') {
                    ctx.fillStyle = '#00ffff';
                } else if (this.color === 'orange') {
                    ctx.fillStyle = '#ff6600';
                } else {
                    ctx.fillStyle = '#ff0000';
                }
                
                ctx.fill();
            }
            
            // Check if point is inside node
            containsPoint(x, y) {
                const dx = this.x - x;
                const dy = this.y - y;
                return Math.sqrt(dx * dx + dy * dy) <= this.radius;
            }
        }
        
        // Connection class for links between nodes
        class Connection {
            constructor(node1, node2, mode) {
                this.node1 = node1;
                this.node2 = node2;
                this.pulsePhase = Math.random() * Math.PI * 2;
                this.mode = mode;
            }
            
            // Update connection properties for animation
            update(pulseSpeed) {
                this.pulsePhase += 0.01 * pulseSpeed * (this.mode === 'cyber' ? 1.5 : 1);
            }
            
            // Draw connection on canvas
            draw(ctx) {
                const dx = this.node2.x - this.node1.x;
                const dy = this.node2.y - this.node1.y;
                const distance = Math.sqrt(dx * dx + dy * dy);
                
                // Only draw connections for nearby nodes
                const maxDistance = this.mode === 'cyber' ? 150 : 200;
                if (distance > maxDistance) return;
                
                const pulse = Math.sin(this.pulsePhase) * 0.5 + 0.5;
                const alpha = (0.3 + pulse * 0.7) * (1 - distance / maxDistance);
                
                ctx.beginPath();
                ctx.moveTo(this.node1.x, this.node1.y);
                ctx.lineTo(this.node2.x, this.node2.y);
                
                // Complex mode has gradient connections
                if (this.mode === 'complex') {
                    // Determine connection color based on node colors
                    let color1, color2;
                    
                    if (this.node1.color === 'green') {
                        color1 = [57, 255, 20];
                    } else if (this.node1.color === 'cyan') {
                        color1 = [0, 255, 255];
                    } else if (this.node1.color === 'orange') {
                        color1 = [255, 100, 0];
                    } else {
                        color1 = [255, 0, 0];
                    }
                    
                    if (this.node2.color === 'green') {
                        color2 = [57, 255, 20];
                    } else if (this.node2.color === 'cyan') {
                        color2 = [0, 255, 255];
                    } else if (this.node2.color === 'orange') {
                        color2 = [255, 100, 0];
                    } else {
                        color2 = [255, 0, 0];
                    }
                    
                    // Create gradient for connection
                    const gradient = ctx.createLinearGradient(
                        this.node1.x, this.node1.y,
                        this.node2.x, this.node2.y
                    );
                    
                    gradient.addColorStop(0, `rgba(${color1[0]}, ${color1[1]}, ${color1[2]}, ${alpha})`);
                    gradient.addColorStop(1, `rgba(${color2[0]}, ${color2[1]}, ${color2[2]}, ${alpha})`);
                    
                    ctx.strokeStyle = gradient;
                } else {
                    // Cyber mode has simpler cyan connections
                    ctx.strokeStyle = `rgba(0, 255, 255, ${alpha})`;
                }
                
                ctx.lineWidth = 1 + pulse * (this.mode === 'cyber' ? 2 : 1);
                ctx.stroke();
            }
        }
        
        // Network class to manage nodes and connections
        class Network {
            constructor() {
                this.nodes = [];
                this.connections = [];
                this.nodeIntensity = 70;
                this.pulseSpeed = 10;
                this.nodeCount = 150;
                this.mode = 'cyber';
                // Add properties for interaction
                this.draggedNodes = new Map(); // Support for multiple dragged nodes (multitouch)
                this.isMobile = /Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent);
                // Add properties for improved interaction
                this.interactionRadius = 300;
                this.interactionStrength = 2;
                this.lastInteractionTime = 0;
                this.interactionCooldown = 16; // ~60fps
                // Properties for gesture recognition
                this.pinchStartDistance = 0;
                this.pinchStartNodeCount = this.nodeCount;
                this.touchIndicators = document.getElementById('touchIndicators');
            }
            
            // Generate nodes and connections for the network
            generateNodes() {
                this.nodes = [];
                this.connections = [];
                
                for (let i = 0; i < this.nodeCount; i++) {
                    const x = Math.random() * canvas.width;
                    const y = Math.random() * canvas.height;
                    const radius = 3 + Math.random() * 4;
                    
                    // Assign colors with distribution
                    const rand = Math.random();
                    let color;
                    if (rand < 0.35) {
                        color = 'green';
                    } else if (rand < 0.65) {
                        color = 'cyan';
                    } else if (rand < 0.85) {
                        color = 'orange';
                    } else {
                        color = 'red';
                    }
                    
                    this.nodes.push(new Node(x, y, radius, color, this.mode));
                }
                
                // Create connections between nearby nodes
                for (let i = 0; i < this.nodes.length; i++) {
                    for (let j = i + 1; j < this.nodes.length; j++) {
                        const dx = this.nodes[i].x - this.nodes[j].x;
                        const dy = this.nodes[i].y - this.nodes[j].y;
                        const distance = Math.sqrt(dx * dx + dy * dy);
                        
                        const connectionChance = this.mode === 'cyber' ? 0.4 : 0.3;
                        const maxDistance = this.mode === 'cyber' ? 120 : 150;
                        
                        if (distance < maxDistance && Math.random() < connectionChance) {
                            this.connections.push(new Connection(this.nodes[i], this.nodes[j], this.mode));
                        }
                    }
                }
            }
            
            // Update all nodes and connections
            update() {
                for (const node of this.nodes) {
                    node.update(this.pulseSpeed);
                }
                
                for (const connection of this.connections) {
                    connection.update(this.pulseSpeed);
                }
            }
            
            // Draw the entire network
            draw() {
                // Clear canvas with a slight fade effect for trails
                ctx.fillStyle = this.mode === 'cyber' ? 'rgba(10, 10, 22, 0.05)' : 'rgba(10, 10, 22, 0.1)';
                ctx.fillRect(0, 0, canvas.width, canvas.height);
                
                // Draw connections first (so they appear behind nodes)
                for (const connection of this.connections) {
                    connection.draw(ctx);
                }
                
                // Draw nodes
                for (const node of this.nodes) {
                    node.draw(ctx);
                }
            }
            
            // Change mode and regenerate network
            setMode(mode) {
                this.mode = mode;
                this.generateNodes();
                document.getElementById('modeIndicator').textContent = 
                    mode === 'cyber' ? 'CYBER/TECH' : 'COMPLEXO';
            }
            
            // Handle mouse/touch interaction with performance optimization
            handleInteraction(x, y, isDragging = false) {
                const now = Date.now();
                
                // Throttle interactions for better performance
                if (now - this.lastInteractionTime < this.interactionCooldown) {
                    return;
                }
                this.lastInteractionTime = now;
                
                // For mobile, only interact when dragging specific nodes
                if (this.isMobile && this.draggedNodes.size > 0) {
                    // Dragged nodes are handled in the touchmove event
                    return;
                }
                
                // For desktop, repel nodes from cursor with optimized calculation
                if (!this.isMobile) {
                    // Use a more subtle interaction for better user experience
                    const interactionStrength = this.interactionStrength * 0.7; // Reduced strength for smoother interaction
                    
                    for (const node of this.nodes) {
                        const dx = node.x - x;
                        const dy = node.y - y;
                        const distance = Math.sqrt(dx * dx + dy * dy);
                        
                        if (distance < this.interactionRadius && distance > 0) {
                            // Calculate repulsion force with inverse square falloff for smoother effect
                            const force = (this.interactionRadius - distance) / this.interactionRadius;
                            const repulsion = force * interactionStrength / distance;
                            
                            node.x += dx * repulsion;
                            node.y += dy * repulsion;
                            
                            // Constrain nodes to canvas
                            node.x = Math.max(node.radius, Math.min(canvas.width - node.radius, node.x));
                            node.y = Math.max(node.radius, Math.min(canvas.height - node.radius, node.y));
                        }
                    }
                }
            }
            
            // Find node at position (for mobile interaction)
            findNodeAt(x, y) {
                // Check nodes in reverse order (top-most nodes first)
                for (let i = this.nodes.length - 1; i >= 0; i--) {
                    if (this.nodes[i].containsPoint(x, y)) {
                        return this.nodes[i];
                    }
                }
                return null;
            }
            
            // Start dragging a node (for mobile multitouch)
            startDrag(touchId, x, y) {
                const node = this.findNodeAt(x, y);
                if (node) {
                    // Visual feedback for node selection
                    node.baseRadius *= 1.5; // Enlarge selected node
                    this.draggedNodes.set(touchId, node);
                    
                    // Create touch indicator
                    this.createTouchIndicator(x, y);
                }
            }
            
            // Update dragged node position (for mobile multitouch)
            updateDrag(touchId, x, y) {
                const node = this.draggedNodes.get(touchId);
                if (node) {
                    node.x = x;
                    node.y = y;
                    
                    // Constrain node to canvas
                    node.x = Math.max(node.radius, Math.min(canvas.width - node.radius, node.x));
                    node.y = Math.max(node.radius, Math.min(canvas.height - node.radius, node.y));
                    
                    // Update touch indicator
                    this.createTouchIndicator(x, y);
                }
            }
            
            // Stop dragging (for mobile multitouch)
            stopDrag(touchId) {
                const node = this.draggedNodes.get(touchId);
                if (node) {
                    // Restore original size
                    node.baseRadius /= 1.5;
                    this.draggedNodes.delete(touchId);
                }
            }
            
            // Create visual indicator for touch points
            createTouchIndicator(x, y) {
                if (!this.isMobile) return;
                
                const indicator = document.createElement('div');
                indicator.className = 'touch-indicator';
                indicator.style.left = x + 'px';
                indicator.style.top = y + 'px';
                this.touchIndicators.appendChild(indicator);
                
                // Remove indicator after animation
                setTimeout(() => {
                    if (indicator.parentNode) {
                        indicator.parentNode.removeChild(indicator);
                    }
                }, 500);
            }
            
            // Handle pinch gesture for node count adjustment
            handlePinch(startDistance, endDistance) {
                if (this.pinchStartDistance === 0) {
                    this.pinchStartDistance = startDistance;
                    this.pinchStartNodeCount = this.nodeCount;
                }
                
                const scale = endDistance / this.pinchStartDistance;
                const newCount = Math.max(50, Math.min(500, Math.round(this.pinchStartNodeCount * scale)));
                
                if (newCount !== this.nodeCount) {
                    this.nodeCount = newCount;
                    this.generateNodes();
                    document.getElementById('nodeCount').textContent = this.nodeCount;
                    document.getElementById('nodeCountSlider').value = this.nodeCount;
                    document.getElementById('nodeCountValue').textContent = this.nodeCount;
                }
            }
            
            // Reset pinch gesture tracking
            resetPinch() {
                this.pinchStartDistance = 0;
                this.pinchStartNodeCount = this.nodeCount;
            }
        }
        
        // Create network instance
        const network = new Network();
        network.generateNodes();

        // NOTE: these three were previously used (in the mousemove/mousedown/mouseup handlers
        // below) without ever being declared, which created implicit globals — sloppy and fragile
        // (would throw a ReferenceError in strict mode). Declared explicitly here instead.
        let mouseX = 0;
        let mouseY = 0;
        let isMouseDown = false;

        // UI Controls
        const nodeIntensitySlider = document.getElementById('nodeIntensity');
        const nodeIntensityValue = document.getElementById('nodeIntensityValue');
        const pulseSpeedSlider = document.getElementById('pulseSpeed');
        const pulseSpeedValue = document.getElementById('pulseSpeedValue');
        const nodeCountSlider = document.getElementById('nodeCountSlider');
        const nodeCountValue = document.getElementById('nodeCountValue');
        const resetButton = document.getElementById('resetButton');
        const cyberModeBtn = document.getElementById('cyberModeBtn');
        const complexModeBtn = document.getElementById('complexModeBtn');
        const toggleControlsBtn = document.getElementById('toggleControls');
        const toggleCardBtn = document.getElementById('toggleCard');
        const controlsPanel = document.querySelector('.controls');
        const cardPanel = document.querySelector('.card');
        
        // Update node intensity
        nodeIntensitySlider.addEventListener('input', function() {
            network.nodeIntensity = this.value;
            nodeIntensityValue.textContent = this.value;
        });
        
        // Update pulse speed
        pulseSpeedSlider.addEventListener('input', function() {
            network.pulseSpeed = this.value;
            pulseSpeedValue.textContent = this.value;
        });
        
        // Update node count
        nodeCountSlider.addEventListener('input', function() {
            network.nodeCount = parseInt(this.value);
            nodeCountValue.textContent = this.value;
            document.getElementById('nodeCount').textContent = this.value;
            network.generateNodes();
        });
        
        // Switch to cyber mode
        cyberModeBtn.addEventListener('click', function() {
            network.setMode('cyber');
            cyberModeBtn.classList.add('active');
            complexModeBtn.classList.remove('active');
        });
        
        // Switch to complex mode
        complexModeBtn.addEventListener('click', function() {
            network.setMode('complex');
            complexModeBtn.classList.add('active');
            cyberModeBtn.classList.remove('active');
        });
        
        // Toggle controls panel on mobile
        toggleControlsBtn.addEventListener('click', function() {
            controlsPanel.classList.toggle('hidden');
        });
        
        // Toggle card panel on mobile
        toggleCardBtn.addEventListener('click', function() {
            cardPanel.classList.toggle('hidden');
        });
        
        // NOTE: updates the on-screen slider labels + node-count badge to match the network's
        // current values. Previously called from the reset handler below without ever being
        // defined, which threw a ReferenceError in the console on every reset click.
        function updateControlValues() {
            nodeIntensityValue.textContent = network.nodeIntensity;
            pulseSpeedValue.textContent = network.pulseSpeed;
            nodeCountValue.textContent = network.nodeCount;
            document.getElementById('nodeCount').textContent = network.nodeCount;
        }

        // Reset button functionality
        // NOTE: this used to be split across two separate click listeners on the same button
        // (one just called network.generateNodes(), the other reset the sliders too) — merged
        // into the single, more complete handler below.
        resetButton.addEventListener('click', function() {
            // Reset all sliders to default values
            nodeIntensitySlider.value = 70;
            pulseSpeedSlider.value = 10;
            nodeCountSlider.value = 150;

            // Update network with default values
            network.nodeIntensity = 70;
            network.pulseSpeed = 10;
            network.nodeCount = 150;

            // Regenerate nodes
            network.generateNodes();

            // Update display values
            updateControlValues();
        });

        // NOTE: mouse tracking used to be split across two separate 'mousemove' listeners on the
        // same canvas (one computing its own local x/y, the other assigning to mouseX/mouseY) —
        // merged into a single listener so network.handleInteraction() only runs once per event.
        canvas.addEventListener('mousemove', function(e) {
            if (network.isMobile) return;
            const rect = canvas.getBoundingClientRect();
            mouseX = e.clientX - rect.left;
            mouseY = e.clientY - rect.top;
            network.handleInteraction(mouseX, mouseY, isMouseDown);
        });

        // Track mouse down
        canvas.addEventListener('mousedown', function() {
            isMouseDown = true;
            network.handleInteraction(mouseX, mouseY, true);
        });

        // Track mouse up
        canvas.addEventListener('mouseup', function() {
            isMouseDown = false;
        });
        
        // Touch interaction for mobile
        let activeTouches = new Map(); // Track active touches
        
        // Handle touch start
        canvas.addEventListener('touchstart', function(e) {
            e.preventDefault(); // Prevent default touch behavior
            
            for (let i = 0; i < e.changedTouches.length; i++) {
                const touch = e.changedTouches[i];
                const x = touch.clientX;
                const y = touch.clientY;
                
                // Store touch
                activeTouches.set(touch.identifier, { x, y });
                
                // Start dragging if we have a node at this position
                network.startDrag(touch.identifier, x, y);
            }
            
            // Handle pinch gesture if exactly two touches
            if (activeTouches.size === 2) {
                const touches = Array.from(activeTouches.values());
                const dx = touches[1].x - touches[0].x;
                const dy = touches[1].y - touches[0].y;
                const distance = Math.sqrt(dx * dx + dy * dy);
                network.handlePinch(distance, distance);
            }
        }, { passive: false });
        
        // Handle touch move
        canvas.addEventListener('touchmove', function(e) {
            e.preventDefault(); // Prevent default touch behavior
            
            for (let i = 0; i < e.changedTouches.length; i++) {
                const touch = e.changedTouches[i];
                const x = touch.clientX;
                const y = touch.clientY;
                
                // Update touch position
                activeTouches.set(touch.identifier, { x, y });
                
                // Update dragged node
                network.updateDrag(touch.identifier, x, y);
            }
            
            // Handle pinch gesture if exactly two touches
            if (activeTouches.size === 2) {
                const touches = Array.from(activeTouches.values());
                const dx = touches[1].x - touches[0].x;
                const dy = touches[1].y - touches[0].y;
                const distance = Math.sqrt(dx * dx + dy * dy);
                network.handlePinch(network.pinchStartDistance, distance);
            }
        }, { passive: false });
        
        // Handle touch end
        canvas.addEventListener('touchend', function(e) {
            for (let i = 0; i < e.changedTouches.length; i++) {
                const touch = e.changedTouches[i];
                
                // Stop dragging
                network.stopDrag(touch.identifier);
                
                // Remove touch
                activeTouches.delete(touch.identifier);
            }
            
            // Reset pinch if less than two touches remain
            if (activeTouches.size < 2) {
                network.resetPinch();
            }
        });
        
        // Handle touch cancel
        canvas.addEventListener('touchcancel', function(e) {
            for (let i = 0; i < e.changedTouches.length; i++) {
                const touch = e.changedTouches[i];
                
                // Stop dragging
                network.stopDrag(touch.identifier);
                
                // Remove touch
                activeTouches.delete(touch.identifier);
            }
            
            // Reset pinch if less than two touches remain
            if (activeTouches.size < 2) {
                network.resetPinch();
            }
        });
        
        // Binary rain effect
        function createBinaryRain() {
            const binaryRain = document.getElementById('binaryRain');
            const digits = ['0', '1'];
            
            // Create initial binary digits
            for (let i = 0; i < 50; i++) {
                const digit = document.createElement('div');
                digit.className = 'binary-digit';
                digit.textContent = digits[Math.floor(Math.random() * digits.length)];
                digit.style.left = Math.random() * 100 + 'vw';
                digit.style.top = Math.random() * 100 + 'vh';
                digit.style.animationDuration = (Math.random() * 5 + 3) + 's';
                digit.style.opacity = Math.random() * 0.5 + 0.1;
                binaryRain.appendChild(digit);
            }
        }
        
        // Initialize binary rain
        createBinaryRain();
        
        // Animation loop
        function animate() {
            network.update();
            network.draw();
            requestAnimationFrame(animate);
        }
        
        // Start animation
        animate();
        
        // Hide controls and card by default on mobile
        if (/Android|webOS|iPhone|iPad|iPod|BlackBerry|IEMobile|Opera Mini/i.test(navigator.userAgent)) {
            controlsPanel.classList.add('hidden');
            cardPanel.classList.add('hidden');
        }
    
