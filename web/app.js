const CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const CLASSES = ["glioma", "meningioma", "notumor", "pituitary"];
const MEAN_BGR = [103.939, 116.779, 123.68];

const status = document.querySelector("#model-status");
const progress = document.querySelector("#loading-progress");
const dropZone = document.querySelector("#drop-zone");
const fileInput = document.querySelector("#file-input");
const preview = document.querySelector("#preview");
const prompt = document.querySelector("#upload-prompt");
const resultCard = document.querySelector("#result-card");
const errorMessage = document.querySelector("#error-message");
let session;

async function loadModel() {
  try {
    ort.env.wasm.wasmPaths = CDN;
    progress.style.width = "45%";
    session = await ort.InferenceSession.create("model/model.onnx", { executionProviders: ["wasm"] });
    progress.style.width = "100%";
    status.textContent = "AI model ready";
  } catch (error) {
    status.textContent = "Model could not be loaded";
    showError("We couldn't load the classifier. Please refresh the page and check your connection.");
  }
}

function showError(message) { errorMessage.textContent = message; errorMessage.hidden = false; }
function clearError() { errorMessage.hidden = true; }

function displayImage(source) {
  preview.src = source;
  preview.hidden = false;
  prompt.hidden = true;
}

function imageToTensor(image) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 224;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  // Canvas resizing matches app.py's non-nearest-neighbor Pillow resize.
  context.drawImage(image, 0, 0, 224, 224);
  const pixels = context.getImageData(0, 0, 224, 224).data;
  const data = new Float32Array(224 * 224 * 3);
  for (let pixel = 0, offset = 0; pixel < pixels.length; pixel += 4, offset += 3) {
    data[offset] = pixels[pixel + 2] - MEAN_BGR[0];
    data[offset + 1] = pixels[pixel + 1] - MEAN_BGR[1];
    data[offset + 2] = pixels[pixel] - MEAN_BGR[2];
  }
  return new ort.Tensor("float32", data, [1, 224, 224, 3]);
}

function softmax(values) {
  const maximum = Math.max(...values);
  const exponents = values.map(value => Math.exp(value - maximum));
  const total = exponents.reduce((sum, value) => sum + value, 0);
  return exponents.map(value => value / total);
}

function renderResult(rawOutput) {
  const values = Array.from(rawOutput);
  const probabilities = values.every(value => value >= 0 && value <= 1) && Math.abs(values.reduce((a, b) => a + b, 0) - 1) < .01 ? values : softmax(values);
  const topIndex = probabilities.indexOf(Math.max(...probabilities));
  const confidence = probabilities[topIndex];
  const label = document.querySelector("#result-label");
  label.textContent = topIndex === 2 ? "No tumor detected" : `Tumor detected: ${CLASSES[topIndex]}`;
  label.className = `result-label ${topIndex === 2 ? "no-tumor" : "tumor"}`;
  document.querySelector("#confidence").textContent = `${(confidence * 100).toFixed(1)}% confidence`;
  document.querySelector("#low-confidence").hidden = confidence >= .6;
  document.querySelector("#probability-bars").innerHTML = probabilities.map((value, index) => `
    <div class="probability-row"><span>${CLASSES[index]}</span><div class="bar"><span style="width:${value * 100}%"></span></div><strong>${(value * 100).toFixed(1)}%</strong></div>`).join("");
  resultCard.hidden = false;
}

async function classifyImage(image) {
  if (!session) { showError("The model is still loading. Please wait a moment and try again."); return; }
  try {
    clearError();
    const inputName = session.inputNames[0];
    const output = await session.run({ [inputName]: imageToTensor(image) });
    renderResult(output[session.outputNames[0]].data);
  } catch (error) { showError("We couldn't classify that image. Please try a different MRI image."); }
}

function loadFile(file) {
  if (!file || !file.type.startsWith("image/")) { showError("Please choose an image file."); return; }
  const reader = new FileReader();
  reader.onerror = () => showError("That image could not be read. Please try another one.");
  reader.onload = () => { displayImage(reader.result); const image = new Image(); image.onload = () => classifyImage(image); image.onerror = () => showError("That image could not be opened."); image.src = reader.result; };
  reader.readAsDataURL(file);
}

dropZone.addEventListener("click", () => fileInput.click());
dropZone.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === " ") fileInput.click(); });
fileInput.addEventListener("change", () => loadFile(fileInput.files[0]));
["dragenter", "dragover"].forEach(type => dropZone.addEventListener(type, event => { event.preventDefault(); dropZone.classList.add("dragover"); }));
["dragleave", "drop"].forEach(type => dropZone.addEventListener(type, event => { event.preventDefault(); dropZone.classList.remove("dragover"); }));
dropZone.addEventListener("drop", event => loadFile(event.dataTransfer.files[0]));
document.querySelector("#reset-button").addEventListener("click", () => { fileInput.value = ""; preview.hidden = true; preview.src = ""; prompt.hidden = false; resultCard.hidden = true; clearError(); });
document.querySelectorAll(".sample-button").forEach(button => button.addEventListener("click", async () => {
  try { const response = await fetch(button.dataset.sample); const blob = await response.blob(); loadFile(new File([blob], button.dataset.sample.split("/").pop(), { type: blob.type || "image/jpeg" })); }
  catch { showError("That sample image is unavailable."); }
}));

loadModel();
