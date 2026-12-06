    // Multiple datasets for variety
    const datasets = [
      {
        input: ["<BOS>", "Comfortable", "executive", "jet"],
        target: ["Comfortable", "executive", "jet", "."],
        vocab: { "<BOS>": 0, "Comfortable": 1, "executive": 2, "jet": 3, ".": 4 }
      },
      {
        input: ["<BOS>", "Hello", "world"],
        target: ["Hello", "world", "!"],
        vocab: { "<BOS>": 0, "Hello": 1, "world": 2, "!": 3 }
      },
      {
        input: ["<BOS>", "Machine", "learning"],
        target: ["Machine", "learning", "models"],
        vocab: { "<BOS>": 0, "Machine": 1, "learning": 2, "models": 3 }
      },
      {
        input: ["<BOS>", "Neural", "networks"],
        target: ["Neural", "networks", "transform"],
        vocab: { "<BOS>": 0, "Neural": 1, "networks": 2, "transform": 3 }
      }
    ];
    
    let currentDataset = 0;
    const d_model = 32;
    const n_heads = 4;
    let model, optimizer;
    let isGPT = true;
    let isTraining = false;
    let epoch = 0;
    let show3D = false;
    let scene, camera, renderer, controls;

    // DOM Elements
    const svgAttn = document.getElementById('attention-svg');
    const svgGrad = document.getElementById('grad-svg');
    const info = document.getElementById('info');
    const lossEl = document.getElementById('loss');
    const epochEl = document.getElementById('epoch');
    const modeEl = document.getElementById('mode');
    const headsEl = document.getElementById('heads');
    const attentionMatrix = document.getElementById('attention-matrix');
    const viz3dContainer = document.getElementById('viz-3d');

    // Initialize 3D visualization
    function init3DVisualization() {
      if (!show3D) return;
      
      // Set up scene
      scene = new THREE.Scene();
      scene.background = new THREE.Color(0x0a0a1a);
      
      // Set up camera
      camera = new THREE.PerspectiveCamera(75, viz3dContainer.clientWidth / viz3dContainer.clientHeight, 0.1, 1000);
      camera.position.z = 5;
      
      // Set up renderer
      renderer = new THREE.WebGLRenderer({ antialias: true });
      renderer.setSize(viz3dContainer.clientWidth, viz3dContainer.clientHeight);
      viz3dContainer.appendChild(renderer.domElement);
      
      // Add controls
      controls = new THREE.OrbitControls(camera, renderer.domElement);
      controls.enableDamping = true;
      controls.dampingFactor = 0.05;
      
      // Add some sample geometry to represent tokens
      const geometry = new THREE.SphereGeometry(0.2, 16, 16);
      const material = new THREE.MeshBasicMaterial({ color: 0x00d4ff });
      
      // Create tokens in 3D space
      const tokens = [];
      for (let i = 0; i < 8; i++) {
        const token = new THREE.Mesh(geometry, material);
        token.position.x = (i % 4) * 0.6 - 0.9;
        token.position.y = Math.floor(i / 4) * 0.6 - 0.3;
        scene.add(token);
        tokens.push(token);
      }
      
      // Add connections between tokens
      const lineMaterial = new THREE.LineBasicMaterial({ color: 0x00ff88 });
      
      for (let i = 0; i < tokens.length; i++) {
        for (let j = i + 1; j < tokens.length; j++) {
          const points = [];
          points.push(tokens[i].position);
          points.push(tokens[j].position);
          
          const geometry = new THREE.BufferGeometry().setFromPoints(points);
          const line = new THREE.Line(geometry, lineMaterial);
          scene.add(line);
        }
      }
      
      // Add lights
      const ambientLight = new THREE.AmbientLight(0x404040);
      scene.add(ambientLight);
      
      const directionalLight = new THREE.DirectionalLight(0xffffff, 0.5);
      directionalLight.position.set(1, 1, 1);
      scene.add(directionalLight);
      
      // Animation loop
      function animate() {
        if (!show3D) return;
        
        requestAnimationFrame(animate);
        controls.update();
        renderer.render(scene, camera);
      }
      
      animate();
      
      // Handle window resize
      window.addEventListener('resize', () => {
        if (!show3D) return;
        
        camera.aspect = viz3dContainer.clientWidth / viz3dContainer.clientHeight;
        camera.updateProjectionMatrix();
        renderer.setSize(viz3dContainer.clientWidth, viz3dContainer.clientHeight);
      });
    }

    // Create token element
    function createToken(text, layerId, idx) {
      const div = document.createElement('div');
      div.className = 'token';
      div.textContent = text;
      div.dataset.word = text;
      div.dataset.layer = layerId;
      div.dataset.idx = idx;
      div.onclick = () => selectToken(text);
      document.querySelector(`#${layerId} .token-cluster`).appendChild(div);
      return div;
    }

    // Clear all layers
    function clearLayers() {
      document.querySelectorAll('.token-cluster').forEach(c => c.innerHTML = '');
      svgAttn.innerHTML = '';
      svgGrad.innerHTML = '';
    }

    // Render architecture based on current mode
    function renderArchitecture() {
      clearLayers();
      const dataset = datasets[currentDataset];
      const inputs = isGPT ? dataset.input : dataset.input;
      const decInputs = isGPT ? dataset.input.slice(0, -1) : dataset.target.slice(0, -1);

      inputs.forEach((t, i) => createToken(t, 'input-layer', i));
      if (!isGPT) inputs.forEach((t, i) => createToken(t, 'encoder-layer', i));
      decInputs.forEach((t, i) => createToken(t, 'decoder-layer', i));
      dataset.target.forEach((t, i) => createToken(t, 'output-layer', i));
      
      // Update attention matrix
      updateAttentionMatrix();
    }

    // Update attention matrix visualization
    function updateAttentionMatrix() {
      attentionMatrix.innerHTML = '';
      const dataset = datasets[currentDataset];
      const tokens = dataset.input;
      
      // Create header row
      const headerRow = document.createElement('div');
      headerRow.className = 'attention-cell';
      headerRow.textContent = '';
      headerRow.style.gridColumn = '1';
      attentionMatrix.appendChild(headerRow);
      
      tokens.forEach(token => {
        const header = document.createElement('div');
        header.className = 'attention-cell';
        header.textContent = token;
        attentionMatrix.appendChild(header);
      });
      
      // Create matrix rows
      tokens.forEach((token, rowIdx) => {
        const rowHeader = document.createElement('div');
        rowHeader.className = 'attention-cell';
        rowHeader.textContent = token;
        rowHeader.style.gridRow = `${rowIdx + 2}`;
        attentionMatrix.appendChild(rowHeader);
        
        tokens.forEach((_, colIdx) => {
          const cell = document.createElement('div');
          cell.className = 'attention-cell';
          // Simulate attention weights (in a real implementation, these would come from the model)
          const attentionValue = Math.random().toFixed(2);
          cell.textContent = attentionValue;
          cell.style.opacity = attentionValue;
          cell.style.gridRow = `${rowIdx + 2}`;
          cell.style.gridColumn = `${colIdx + 2}`;
          attentionMatrix.appendChild(cell);
        });
      });
    }

    // Forward pass animation
    function forwardPass() {
      const path = isGPT ? ['input-layer', 'decoder-layer', 'output-layer'] : ['encoder-layer', 'decoder-layer', 'output-layer'];
      path.forEach((layer, i) => {
        setTimeout(() => {
          document.querySelectorAll(`#${layer} .token`).forEach(t => {
            const pulse = document.createElement('div');
            pulse.className = 'pulse';
            const r = t.getBoundingClientRect();
            const c = document.querySelector('.container').getBoundingClientRect();
            pulse.style.left = (r.left - c.left + 30 - 4) + 'px';
            pulse.style.top = (r.top - c.top + 30 - 4) + 'px';
            document.body.appendChild(pulse);
            setTimeout(() => pulse.remove(), 1500);
          });
        }, i * 800);
      });
    }

    // Backward pass animation
    function backwardPass() {
      const path = isGPT ? ['output-layer', 'decoder-layer', 'input-layer'] : ['output-layer', 'decoder-layer', 'encoder-layer', 'input-layer'];
      path.forEach((layer, i) => {
        setTimeout(() => {
          document.querySelectorAll(`#${layer} .token`).forEach(t => {
            t.classList.add('grad');
            const pulse = document.createElement('div');
            pulse.className = 'grad-pulse';
            const r = t.getBoundingClientRect();
            const c = document.querySelector('.container').getBoundingClientRect();
            pulse.style.left = (r.left - c.left + 30 - 4) + 'px';
            pulse.style.top = (r.top - c.top + 30 - 4) + 'px';
            document.body.appendChild(pulse);
            setTimeout(() => { 
              pulse.remove(); 
              t.classList.remove('grad'); 
            }, 1500);
          });
        }, i * 600);
      });
    }

    // Initialize model
    async function initModel() {
      const vocabSize = Object.keys(datasets[currentDataset].vocab).length;
      model = tf.sequential();
      model.add(tf.layers.embedding({ 
        inputDim: vocabSize, 
        outputDim: d_model,
        inputLength: datasets[currentDataset].input.length
      }));
      model.add(tf.layers.dense({ units: d_model, activation: 'relu' }));
      model.add(tf.layers.dense({ units: vocabSize, activation: 'softmax' }));
      model.compile({ 
        optimizer: tf.train.adam(0.001), 
        loss: 'sparseCategoricalCrossentropy',
        metrics: ['accuracy']
      });
    }

    // Training step
    async function trainStep() {
      if (!isTraining) return;
      
      const dataset = datasets[currentDataset];
      const xs = tf.tensor2d([dataset.input.map(w => dataset.vocab[w])], [1, dataset.input.length]);
      const ys = tf.tensor3d([dataset.target.map(w => [dataset.vocab[w]])], [1, dataset.target.length, 1]);
      
      const h = await model.fit(xs, ys, { epochs: 1, verbose: 0 });
      lossEl.textContent = h.history.loss[0].toFixed(4);
      epoch++; 
      epochEl.textContent = epoch;
      
      xs.dispose(); 
      ys.dispose();
      requestAnimationFrame(trainStep);
    }

    // Select token for inspection
    function selectToken(word) {
      document.querySelectorAll('.token').forEach(t => t.classList.remove('active'));
      document.querySelectorAll(`[data-word="${word}"]`).forEach(t => t.classList.add('active'));
      
      // Highlight tokens with high attention to selected token
      document.querySelectorAll('.token').forEach(t => {
        if (Math.random() > 0.7) { // Simulate attention
          t.classList.add('attention-high');
          setTimeout(() => t.classList.remove('attention-high'), 2000);
        }
      });
      
      info.innerHTML = `Token: <strong>${word}</strong> — Attention weights and gradients active.`;
    }

    // Event listeners
    document.getElementById('mode-gpt').onclick = () => { 
      isGPT = true; 
      modeEl.textContent = "GPT"; 
      renderArchitecture(); 
      document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('mode-gpt').classList.add('active');
    };
    
    document.getElementById('mode-t5').onclick = () => { 
      isGPT = false; 
      modeEl.textContent = "T5"; 
      renderArchitecture(); 
      document.querySelectorAll('.mode-btn').forEach(b => b.classList.remove('active'));
      document.getElementById('mode-t5').classList.add('active');
    };
    
    document.getElementById('toggle-3d').onclick = () => {
      show3D = !show3D;
      viz3dContainer.classList.toggle('active', show3D);
      if (show3D) {
        init3DVisualization();
      } else {
        if (renderer) {
          viz3dContainer.innerHTML = '';
        }
      }
    };
    
    document.getElementById('btn-train').onclick = () => { 
      isTraining = true; 
      trainStep(); 
    };
    
    document.getElementById('btn-pause').onclick = () => { 
      isTraining = false; 
    };
    
    document.getElementById('btn-forward').onclick = forwardPass;
    document.getElementById('btn-backward').onclick = backwardPass;
    
    document.getElementById('btn-reset').onclick = () => { 
      epoch = 0; 
      lossEl.textContent = "0.000"; 
      epochEl.textContent = "0";
      initModel().then(renderArchitecture); 
    };
    
    // Dataset selection
    document.querySelectorAll('.data-btn').forEach(btn => {
      btn.onclick = function() {
        currentDataset = parseInt(this.dataset.dataset);
        document.querySelectorAll('.data-btn').forEach(b => b.classList.remove('active'));
        this.classList.add('active');
        initModel().then(renderArchitecture);
      };
    });

    // Initialize
    initModel().then(() => {
      renderArchitecture();
    });

    // Handle window resize
    window.addEventListener('resize', () => {
      const rect = document.getElementById('layers').getBoundingClientRect();
      svgAttn.setAttribute('viewBox', `0 0 ${rect.width + 100} ${rect.height + 200}`);
      svgGrad.setAttribute('viewBox', `0 0 ${rect.width + 100} ${rect.height + 200}`);
    });
  
