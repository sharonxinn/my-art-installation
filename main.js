import * as THREE from 'three';
import { Hands } from '@mediapipe/hands';

const canvas = document.getElementById('webgl-canvas');
const webcamElement = document.getElementById('webcam');
const monitorCanvas = document.getElementById('skeleton-monitor');
const monitorCtx = monitorCanvas.getContext('2d');

let scene;
let camera;
let renderer;
let clock;

let backgroundMaterial;
let rainMaterial;
let flashMaterial;

let audioContext;
let currentRainIntensity = 0;
let targetRainIntensity = 0;
let isPinched = false;
let leftWasClosed = false;
const AMBIENT_RAIN_INTENSITY = 0.26;
let rainSuppressedByClosedLeftHand = false;

let lastResults = null;
let logFilterInstalled = false;
let fingerCrossLatched = false;
let lastCrossThunderAt = 0;

const CAMERA_FLIP_X = 0.0;
const CROSS_THUNDER_COOLDOWN_MS = 650;

function toDisplayX(x) {
  return CAMERA_FLIP_X > 0.5 ? 1.0 - x : x;
}

function installMediaPipeLogFilter() {
  if (logFilterInstalled) return;
  logFilterInstalled = true;

  const shouldSuppress = (args) => {
    const text = args.map((arg) => String(arg)).join(' ');
    return (
      text.includes('gl_context_webgl.cc') ||
      text.includes('gl_context.cc') ||
      text.includes('OpenGL error checking is disabled') ||
      text.includes('Successfully created a WebGL context') ||
      text.includes('GL version:')
    );
  };

  const baseInfo = console.info.bind(console);
  const baseWarn = console.warn.bind(console);
  const baseLog = console.log.bind(console);

  console.info = (...args) => {
    if (shouldSuppress(args)) return;
    baseInfo(...args);
  };

  console.warn = (...args) => {
    if (shouldSuppress(args)) return;
    baseWarn(...args);
  };

  console.log = (...args) => {
    if (shouldSuppress(args)) return;
    baseLog(...args);
  };
}

function ensureAudioContext() {
  if (!audioContext) {
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
  }
  if (audioContext.state === 'suspended') {
    audioContext.resume().catch(() => {
      // Ignore failed resume attempts until next user gesture.
    });
  }
}

function playProceduralThunder() {
  ensureAudioContext();
  if (!audioContext || audioContext.state !== 'running') return;

  const duration = 3.4;
  const sampleRate = audioContext.sampleRate;
  const bufferSize = Math.floor(sampleRate * duration);
  const buffer = audioContext.createBuffer(1, bufferSize, sampleRate);
  const data = buffer.getChannelData(0);

  for (let i = 0; i < bufferSize; i += 1) {
    const t = i / bufferSize;
    const envelope = Math.exp(-4.8 * t);
    data[i] = (Math.random() * 2 - 1) * envelope;
  }

  const noiseSource = audioContext.createBufferSource();
  noiseSource.buffer = buffer;

  const lowPass = audioContext.createBiquadFilter();
  lowPass.type = 'lowpass';
  lowPass.frequency.value = 300;
  lowPass.Q.value = 0.7;

  const gain = audioContext.createGain();
  const now = audioContext.currentTime;
  gain.gain.setValueAtTime(0.0001, now);
  gain.gain.exponentialRampToValueAtTime(1.1, now + 0.04);
  gain.gain.exponentialRampToValueAtTime(0.38, now + 0.45);
  gain.gain.exponentialRampToValueAtTime(0.001, now + duration);

  noiseSource.connect(lowPass);
  lowPass.connect(gain);
  gain.connect(audioContext.destination);

  noiseSource.start();
}

function createFullscreenPlaneGeometry(distanceFromCamera, overscan = 1.08) {
  const vFov = THREE.MathUtils.degToRad(camera.fov);
  const viewHeight = 2 * Math.tan(vFov / 2) * distanceFromCamera;
  const viewWidth = viewHeight * camera.aspect;
  return new THREE.PlaneGeometry(viewWidth * overscan, viewHeight * overscan);
}

function initThreeJS() {
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 0.1, 1000);
  camera.position.z = 5;

  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setClearColor(0x9fd0ff, 1);

  clock = new THREE.Clock();

  const backgroundGeometry = createFullscreenPlaneGeometry(12.5, 1.16);
  backgroundMaterial = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uRainIntensity: { value: 0 },
      uFlipX: { value: CAMERA_FLIP_X }
    },
    vertexShader: `
      varying vec2 vUv;
      void main() {
        vUv = uv;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec2 vUv;
      uniform float uTime;
      uniform float uRainIntensity;
      uniform float uFlipX;

      float hash(vec2 p) {
        p = fract(p * vec2(123.34, 456.21));
        p += dot(p, p + 45.32);
        return fract(p.x * p.y);
      }

      float noise(vec2 p) {
        vec2 i = floor(p);
        vec2 f = fract(p);
        vec2 u = f * f * (3.0 - 2.0 * f);
        float a = hash(i);
        float b = hash(i + vec2(1.0, 0.0));
        float c = hash(i + vec2(0.0, 1.0));
        float d = hash(i + vec2(1.0, 1.0));
        return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
      }

      float fbm(vec2 p) {
        float v = 0.0;
        float a = 0.5;
        for (int i = 0; i < 5; i++) {
          v += a * noise(p);
          p *= 2.0;
          a *= 0.5;
        }
        return v;
      }

      void main() {
        vec2 uv = vec2(mix(vUv.x, 1.0 - vUv.x, uFlipX), vUv.y);

        float horizon = 0.42;
        float skyMask = smoothstep(horizon - 0.05, horizon + 0.18, uv.y);
        float landMask = 1.0 - skyMask;

        float cloud = fbm(vec2(uv.x * 4.0 + uTime * 0.01, uv.y * 2.0));
        vec3 skyTop = vec3(0.50, 0.72, 0.96);
        vec3 skyBottom = vec3(0.82, 0.91, 1.00);
        vec3 sky = mix(skyBottom, skyTop, smoothstep(0.0, 1.0, uv.y));
        sky += vec3(0.16, 0.18, 0.20) * cloud * 0.16;

        float mountainNoise = fbm(vec2(uv.x * 2.1, 0.0));
        float mountainLine = horizon + 0.05 * sin(uv.x * 5.0 + mountainNoise * 3.0) + 0.05 * mountainNoise;
        float mountainMask = 1.0 - smoothstep(mountainLine - 0.03, mountainLine + 0.06, uv.y);

        float hillNoise = fbm(vec2(uv.x * 6.0, uTime * 0.02));
        float groundHeight = 0.12 + 0.06 * hillNoise + 0.03 * sin(uv.x * 11.0 + hillNoise * 4.0);
        float groundLine = groundHeight;
        float groundTop = 1.0 - smoothstep(groundLine - 0.01, groundLine + 0.04, uv.y);

        vec3 landBase = vec3(0.18, 0.34, 0.16);
        vec3 landMid = vec3(0.26, 0.48, 0.22);
        vec3 landHighlight = vec3(0.38, 0.64, 0.30);

        float grassPattern = fbm(vec2(uv.x * 10.0, uv.y * 5.0 + uTime * 0.01));
        vec3 land = mix(landBase, landMid, grassPattern);
        land = mix(land, landHighlight, smoothstep(0.55, 0.92, grassPattern));
        land *= mix(1.0, 0.72, uRainIntensity);

        vec3 sceneColor = sky;
        sceneColor = mix(sceneColor, vec3(0.08, 0.09, 0.11), mountainMask * skyMask);
        sceneColor = mix(sceneColor, land, max(landMask, groundTop));

        float mist = smoothstep(0.3, 0.0, abs(uv.y - horizon)) * uRainIntensity * 0.35;
        sceneColor += vec3(0.12, 0.14, 0.16) * mist;

        float sunGlow = smoothstep(0.55, 0.05, distance(uv, vec2(0.52, 0.80)));
        sceneColor += vec3(0.24, 0.22, 0.12) * sunGlow * 0.45;

        float vignette = smoothstep(1.1, 0.15, distance(uv, vec2(0.5)));
        sceneColor *= mix(0.88, 1.0, vignette);

        gl_FragColor = vec4(sceneColor, 1.0);
      }
    `,
    depthWrite: false
  });

  const backgroundMesh = new THREE.Mesh(backgroundGeometry, backgroundMaterial);
  backgroundMesh.position.z = -7.5;
  scene.add(backgroundMesh);

  const rainCount = 100000;
  const rainGeo = new THREE.BufferGeometry();
  const rainPos = new Float32Array(rainCount * 3);

  for (let i = 0; i < rainCount; i += 1) {
    rainPos[i * 3] = (Math.random() - 0.5) * 44;
    rainPos[i * 3 + 1] = (Math.random() - 0.5) * 42;
    rainPos[i * 3 + 2] = (Math.random() - 0.5) * 22;
  }

  rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));

  rainMaterial = new THREE.ShaderMaterial({
    uniforms: {
      uTime: { value: 0 },
      uRainIntensity: { value: 0 }
    },
    vertexShader: `
      uniform float uTime;
      uniform float uRainIntensity;

      void main() {
        vec3 pos = position;
        pos.y -= uTime * (16.0 + 28.0 * uRainIntensity);
        pos.y = mod(pos.y + 21.0, 42.0) - 21.0;

        vec4 mvPosition = modelViewMatrix * vec4(pos, 1.0);
        gl_PointSize = (7.0 + 13.0 * uRainIntensity) / max(0.2, -mvPosition.z);
        gl_Position = projectionMatrix * mvPosition;
      }
    `,
    fragmentShader: `
      uniform float uRainIntensity;

      void main() {
        vec2 uv = gl_PointCoord - vec2(0.5);
        float streak = exp(-(uv.x * uv.x * 160.0 + uv.y * uv.y * 9.0));
        float feather = smoothstep(0.42, 0.0, abs(uv.x));
        float alpha = streak * feather * (0.18 + 0.28 * uRainIntensity);
        gl_FragColor = vec4(0.74, 0.84, 1.0, alpha);
      }
    `,
    transparent: true,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });

  scene.add(new THREE.Points(rainGeo, rainMaterial));

  const flashGeometry = createFullscreenPlaneGeometry(6.0, 1.12);
  flashMaterial = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0,
    blending: THREE.AdditiveBlending,
    depthWrite: false
  });
  const flashPlane = new THREE.Mesh(flashGeometry, flashMaterial);
  flashPlane.position.z = -1.0;
  scene.add(flashPlane);

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);

    backgroundMesh.geometry.dispose();
    backgroundMesh.geometry = createFullscreenPlaneGeometry(12.5, 1.16);

    flashPlane.geometry.dispose();
    flashPlane.geometry = createFullscreenPlaneGeometry(6.0, 1.12);
  });

  animate();
}

function triggerLightning(normX, normY) {
  const pointer = new THREE.Vector3(normX * 2 - 1, -(normY * 2 - 1), 0);
  pointer.unproject(camera);

  const rayDir = pointer.sub(camera.position).normalize();
  const distance = -camera.position.z / rayDir.z;
  let currentPoint = camera.position.clone().add(rayDir.multiplyScalar(distance));

  const points = [currentPoint.clone()];
  const segments = 34;

  for (let i = 0; i < segments; i += 1) {
    const nextPoint = currentPoint.clone();
    nextPoint.y -= 0.22 + Math.random() * 0.85;
    nextPoint.x += (Math.random() - 0.5) * 1.75;
    nextPoint.z += (Math.random() - 0.5) * 0.45;
    points.push(nextPoint);
    currentPoint = nextPoint;
  }

  const lineGeo = new THREE.BufferGeometry().setFromPoints(points);

  const coreMat = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.92,
    blending: THREE.AdditiveBlending
  });

  const blueMat = new THREE.LineBasicMaterial({
    color: 0x6aa3ff,
    transparent: true,
    opacity: 0.65,
    blending: THREE.AdditiveBlending
  });

  const wideMat = new THREE.LineBasicMaterial({
    color: 0x305dff,
    transparent: true,
    opacity: 0.42,
    blending: THREE.AdditiveBlending
  });

  const core = new THREE.Line(lineGeo, coreMat);
  const blue = new THREE.Line(lineGeo, blueMat);
  const wide = new THREE.Line(lineGeo, wideMat);

  blue.scale.set(1.03, 1.03, 1.03);
  wide.scale.set(1.08, 1.08, 1.08);

  scene.add(wide, blue, core);

  flashMaterial.opacity = 0.98;
  playProceduralThunder();

  const decay = setInterval(() => {
    coreMat.opacity *= 0.78;
    blueMat.opacity *= 0.76;
    wideMat.opacity *= 0.7;

    if (coreMat.opacity < 0.05) {
      scene.remove(wide, blue, core);
      lineGeo.dispose();
      coreMat.dispose();
      blueMat.dispose();
      wideMat.dispose();
      clearInterval(decay);
    }
  }, 28);
}

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

function processHands(results) {
  if (!results.multiHandLandmarks || !results.multiHandedness) return;

  let sawLeftHand = false;
  let hasFingerCross = false;

  for (let i = 0; i < results.multiHandLandmarks.length; i += 1) {
    const landmarks = results.multiHandLandmarks[i];
    const handedness = results.multiHandedness[i]?.label;

    if (!landmarks || !handedness) continue;

    if (handedness === 'Left') {
      sawLeftHand = true;
      const wrist = landmarks[0];
      const middleTip = landmarks[12];
      const spread = Math.hypot(middleTip.x - wrist.x, middleTip.y - wrist.y);

      const normalized = clamp((spread - 0.1) / 0.3, 0, 1);
      targetRainIntensity = normalized;

      const isClosed = spread <= 0.1;
      if (isClosed && !leftWasClosed) {
        rainSuppressedByClosedLeftHand = true;
        targetRainIntensity = 0;
        currentRainIntensity = 0;
      }

      if (!isClosed) {
        rainSuppressedByClosedLeftHand = false;
      }
      leftWasClosed = isClosed;
    }

    if (handedness === 'Right') {
      const thumbTip = landmarks[4];
      const indexTip = landmarks[8];
      const pinchDist = Math.hypot(thumbTip.x - indexTip.x, thumbTip.y - indexTip.y);

      if (pinchDist < 0.045) {
        if (!isPinched) {
          isPinched = true;
          triggerLightning(toDisplayX(indexTip.x), indexTip.y);
        }
      } else {
        isPinched = false;
      }
    }

    // Finger cross gesture: index and middle fingertips cross/overlap, edge-trigger thunder.
    const indexTip = landmarks[8];
    const middleTip = landmarks[12];
    const indexPip = landmarks[6];
    const middlePip = landmarks[10];
    const tipDist = Math.hypot(indexTip.x - middleTip.x, indexTip.y - middleTip.y);
    const tipOrder = indexTip.x - middleTip.x;
    const pipOrder = indexPip.x - middlePip.x;
    const crossed = tipDist < 0.06 && tipOrder * pipOrder < 0;

    if (crossed) {
      hasFingerCross = true;
      const now = performance.now();
      if (!fingerCrossLatched && now - lastCrossThunderAt > CROSS_THUNDER_COOLDOWN_MS) {
        lastCrossThunderAt = now;
        fingerCrossLatched = true;
        flashMaterial.opacity = Math.max(flashMaterial.opacity, 0.4);
        playProceduralThunder();
      }
    }
  }

  if (!hasFingerCross) {
    fingerCrossLatched = false;
  }

  if (!sawLeftHand) {
    if (!rainSuppressedByClosedLeftHand) {
      targetRainIntensity = Math.max(targetRainIntensity, AMBIENT_RAIN_INTENSITY);
    }
    leftWasClosed = false;
  }
}

function drawSegment(from, to) {
  monitorCtx.beginPath();
  monitorCtx.moveTo(toDisplayX(from.x) * monitorCanvas.width, from.y * monitorCanvas.height);
  monitorCtx.lineTo(toDisplayX(to.x) * monitorCanvas.width, to.y * monitorCanvas.height);
  monitorCtx.stroke();
}

function drawSkeletonMonitor() {
  monitorCtx.clearRect(0, 0, monitorCanvas.width, monitorCanvas.height);
  monitorCtx.fillStyle = 'rgba(2, 6, 14, 0.62)';
  monitorCtx.fillRect(0, 0, monitorCanvas.width, monitorCanvas.height);

  if (!lastResults || !lastResults.multiHandLandmarks) return;

  const links = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20],
    [0, 17]
  ];

  for (const landmarks of lastResults.multiHandLandmarks) {
    monitorCtx.strokeStyle = 'rgba(130, 191, 255, 0.85)';
    monitorCtx.lineWidth = 1;
    links.forEach(([a, b]) => drawSegment(landmarks[a], landmarks[b]));

    monitorCtx.fillStyle = 'rgba(225, 241, 255, 0.92)';
    landmarks.forEach((point) => {
      const x = toDisplayX(point.x) * monitorCanvas.width;
      const y = point.y * monitorCanvas.height;
      monitorCtx.beginPath();
      monitorCtx.arc(x, y, 1.55, 0, Math.PI * 2);
      monitorCtx.fill();
    });
  }
}

async function initMediaPipe() {
  installMediaPipeLogFilter();

  const handsCdnVersion = '0.4.1675469240';
  const hands = new Hands({
    locateFile: (file) => `https://cdn.jsdelivr.net/npm/@mediapipe/hands@${handsCdnVersion}/${file}`
  });

  hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 1,
    minDetectionConfidence: 0.7,
    minTrackingConfidence: 0.7
  });

  hands.onResults((results) => {
    lastResults = results;
    processHands(results);
  });

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: 'user'
      },
      audio: false
    });

    webcamElement.srcObject = stream;
    await webcamElement.play();

    const trackHands = async () => {
      if (webcamElement.videoWidth > 0) {
        try {
          await hands.send({ image: webcamElement });
        } catch (error) {
          console.warn('Hand frame processing failed:', error);
        }
      }
      requestAnimationFrame(trackHands);
    };

    trackHands();
  } catch (error) {
    console.warn('Camera access unavailable. Hand interaction disabled:', error);
  }
}

function animate() {
  requestAnimationFrame(animate);

  const t = clock.getElapsedTime();

  const hasHands =
    lastResults &&
    lastResults.multiHandLandmarks &&
    lastResults.multiHandLandmarks.length > 0;

  if (rainSuppressedByClosedLeftHand) {
    targetRainIntensity = 0;
  } else if (!hasHands) {
    targetRainIntensity = Math.max(targetRainIntensity * 0.985, AMBIENT_RAIN_INTENSITY);
  }

  currentRainIntensity += (targetRainIntensity - currentRainIntensity) * 0.09;
  currentRainIntensity = clamp(currentRainIntensity, 0, 1);

  backgroundMaterial.uniforms.uTime.value = t;
  backgroundMaterial.uniforms.uRainIntensity.value = currentRainIntensity;

  rainMaterial.uniforms.uTime.value = t;
  rainMaterial.uniforms.uRainIntensity.value = currentRainIntensity;

  flashMaterial.opacity *= 0.82;
  drawSkeletonMonitor();

  renderer.render(scene, camera);
}

window.addEventListener('pointerdown', ensureAudioContext, { passive: true });
window.addEventListener('touchstart', ensureAudioContext, { passive: true });

initThreeJS();
initMediaPipe();
