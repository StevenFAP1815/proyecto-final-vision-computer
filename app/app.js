// Reconocimiento de instrumental dental en el navegador.
// Flujo: cámara o imagen -> preprocesamiento -> modelo ONNX -> umbral -> ficha o "no reconocido".

const CONFIG_URL = "../models/model_config.json";
const MODEL_DIR = "../models/";
const PRODUCTS_URL = "../products/products.json";

// Campos de la ficha que se muestran, en orden, con su etiqueta en pantalla.
const FIELD_LABELS = {
  usage: "Uso",
  material: "Material",
  sterilization: "Esterilización",
  precautions: "Precauciones",
  maintenance: "Mantenimiento",
};

const elements = {
  captureScreen: document.getElementById("capture-screen"),
  resultScreen: document.getElementById("result-screen"),
  camera: document.getElementById("camera"),
  cameraMessage: document.getElementById("camera-message"),
  captureButton: document.getElementById("capture-button"),
  uploadInput: document.getElementById("upload-input"),
  status: document.getElementById("status"),
  photo: document.getElementById("photo"),
  recognized: document.getElementById("recognized"),
  notRecognized: document.getElementById("not-recognized"),
  productName: document.getElementById("product-name"),
  productCategory: document.getElementById("product-category"),
  productFields: document.getElementById("product-fields"),
  productSources: document.getElementById("product-sources"),
  confidenceValue: document.getElementById("confidence-value"),
  confidenceFill: document.getElementById("confidence-fill"),
  thresholdMark: document.getElementById("threshold-mark"),
  confidenceDetail: document.getElementById("confidence-detail"),
  scanAgainButton: document.getElementById("scan-again-button"),
};

let config = null;
let session = null;
let productsByCode = {};
let cameraStream = null;

async function loadResources() {
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
  config = await fetchJson(CONFIG_URL);
  const products = await fetchJson(PRODUCTS_URL);
  productsByCode = Object.fromEntries(products.products.map((p) => [p.code, p]));
  session = await ort.InferenceSession.create(MODEL_DIR + config.model_file, {
    executionProviders: ["wasm"],
  });
}

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`No se pudo cargar ${url} (${response.status})`);
  return response.json();
}

// ---------- Cámara ----------

async function startCamera() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showCameraMessage("Este navegador no permite usar la cámara aquí. Usa «Subir imagen».");
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "environment", width: { ideal: 1920 }, height: { ideal: 1080 } },
      audio: false,
    });
    elements.camera.srcObject = cameraStream;
    elements.cameraMessage.hidden = true;
  } catch (error) {
    showCameraMessage("No se pudo abrir la cámara. Revisa el permiso del navegador o usa «Subir imagen».");
  }
}

function stopCamera() {
  if (cameraStream) cameraStream.getTracks().forEach((track) => track.stop());
  cameraStream = null;
}

function showCameraMessage(text) {
  elements.cameraMessage.textContent = text;
  elements.cameraMessage.hidden = false;
}

// ---------- Preprocesamiento (igual que src/data.py: eval_transform) ----------

// Copia la imagen completa al lienzo de la foto y devuelve ese lienzo.
function drawPhoto(source, width, height) {
  const canvas = elements.photo;
  canvas.width = width;
  canvas.height = height;
  canvas.getContext("2d").drawImage(source, 0, 0, width, height);
  return canvas;
}

// Rellena a cuadrado con el color medio, redimensiona a image_size y normaliza.
// Devuelve un tensor [1, 3, size, size] en orden de canales RGB.
function preprocess(sourceCanvas) {
  const size = config.image_size;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const context = canvas.getContext("2d");
  const [r, g, b] = config.pad_color_rgb;
  context.fillStyle = `rgb(${r}, ${g}, ${b})`;
  context.fillRect(0, 0, size, size);

  const scale = size / Math.max(sourceCanvas.width, sourceCanvas.height);
  const width = sourceCanvas.width * scale;
  const height = sourceCanvas.height * scale;
  context.imageSmoothingEnabled = true;
  context.imageSmoothingQuality = "high";
  context.drawImage(sourceCanvas, (size - width) / 2, (size - height) / 2, width, height);

  const pixels = context.getImageData(0, 0, size, size).data;
  const area = size * size;
  const data = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    for (let channel = 0; channel < 3; channel++) {
      const value = pixels[i * 4 + channel] / 255;
      data[channel * area + i] = (value - config.mean[channel]) / config.std[channel];
    }
  }
  return new ort.Tensor("float32", data, [1, 3, size, size]);
}

// ---------- Reconocimiento ----------

async function recognize(sourceCanvas) {
  if (!session) {
    elements.status.textContent = "El modelo todavía se está cargando. Espera unos segundos.";
    await startCamera();
    return;
  }
  elements.status.textContent = "Analizando…";
  const start = performance.now();
  const input = preprocess(sourceCanvas);
  const output = await session.run({ [config.input_name]: input });
  const probabilities = Array.from(output[config.output_name].data);
  const elapsedMs = performance.now() - start;

  let bestIndex = 0;
  probabilities.forEach((p, i) => { if (p > probabilities[bestIndex]) bestIndex = i; });
  const confidence = probabilities[bestIndex];
  const code = config.classes[bestIndex];
  showResult(code, confidence, elapsedMs);
}

function showResult(code, confidence, elapsedMs) {
  const accepted = confidence >= config.threshold;
  const product = productsByCode[code];

  elements.recognized.hidden = !accepted;
  elements.notRecognized.hidden = accepted;
  if (accepted) fillProductSheet(product);

  const percent = (confidence * 100).toLocaleString("es", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  elements.confidenceValue.textContent = `${percent} %`;
  elements.confidenceFill.style.width = `${confidence * 100}%`;
  elements.confidenceFill.classList.toggle("low", !accepted);
  elements.thresholdMark.style.left = `${config.threshold * 100}%`;
  elements.confidenceDetail.textContent =
    `Umbral: ${(config.threshold * 100).toFixed(0)} %. ` +
    (accepted ? "" : `Predicción más probable: ${product ? product.name : code}. `) +
    `Tiempo de análisis: ${Math.round(elapsedMs)} ms.`;

  showScreen("result");
}

function fillProductSheet(product) {
  elements.productName.textContent = product.name;
  elements.productCategory.textContent = product.category;
  elements.productFields.replaceChildren(
    ...Object.entries(FIELD_LABELS).map(([field, label]) => {
      const item = document.createElement("div");
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = label;
      description.textContent = product[field];
      item.append(term, description);
      return item;
    })
  );
  elements.productSources.replaceChildren(
    ...(product.sources || []).map((source) => {
      const item = document.createElement("li");
      item.textContent = source;
      return item;
    })
  );
}

// ---------- Pantallas y eventos ----------

function showScreen(name) {
  elements.captureScreen.hidden = name !== "capture";
  elements.resultScreen.hidden = name !== "result";
  window.scrollTo(0, 0);
}

async function onCapture() {
  const video = elements.camera;
  if (!video.videoWidth) return;
  const canvas = drawPhoto(video, video.videoWidth, video.videoHeight);
  stopCamera();
  await recognize(canvas);
}

async function onUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  const bitmap = await createImageBitmap(file, { imageOrientation: "from-image" });
  const canvas = drawPhoto(bitmap, bitmap.width, bitmap.height);
  bitmap.close();
  event.target.value = "";
  stopCamera();
  await recognize(canvas);
}

async function onScanAgain() {
  showScreen("capture");
  elements.status.textContent = "Listo. Encuadra un solo instrumento y toma la foto.";
  await startCamera();
}

async function main() {
  elements.captureButton.addEventListener("click", onCapture);
  elements.uploadInput.addEventListener("change", onUpload);
  elements.scanAgainButton.addEventListener("click", onScanAgain);
  startCamera();
  try {
    await loadResources();
    elements.captureButton.disabled = false;
    elements.status.textContent = "Listo. Encuadra un solo instrumento y toma la foto.";
  } catch (error) {
    elements.status.textContent = `Error al cargar la aplicación: ${error.message}`;
  }
}

main();
