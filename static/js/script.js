// DOM Elements
const fileInput = document.getElementById("fileInput");
const uploadArea = document.getElementById("uploadArea");
const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const analyzeBtn = document.getElementById("analyzeBtn");
const loadingSection = document.getElementById("loadingSection");
const resultsSection = document.getElementById("resultsSection");
const errorSection = document.getElementById("errorSection");

// Result elements
const resultHeader = document.getElementById("resultHeader");
const confidenceBadge = document.getElementById("confidenceBadge");
const resultValue = document.getElementById("resultValue");
const confidenceValue = document.getElementById("confidenceValue");
const framesValue = document.getElementById("framesValue");
const visualizationImg = document.getElementById("visualizationImg");
const errorMessage = document.getElementById("errorMessage");

// Event Listeners
fileInput.addEventListener("change", handleFileSelect);
uploadArea.addEventListener("dragover", handleDragOver);
uploadArea.addEventListener("dragleave", handleDragLeave);
uploadArea.addEventListener("drop", handleDrop);
analyzeBtn.addEventListener("click", analyzeVideo);

function handleFileSelect(event) {
  const file = event.target.files[0];
  if (file) {
    displayFileInfo(file);
  }
}

function handleDragOver(event) {
  event.preventDefault();
  uploadArea.classList.add("dragover");
}

function handleDragLeave(event) {
  event.preventDefault();
  uploadArea.classList.remove("dragover");
}

function handleDrop(event) {
  event.preventDefault();
  uploadArea.classList.remove("dragover");

  const files = event.dataTransfer.files;
  if (files.length > 0) {
    const file = files[0];
    if (isValidFileType(file)) {
      fileInput.files = files;
      displayFileInfo(file);
    } else {
      showError("Please select a valid video file (MP4, AVI, MOV, MKV)");
    }
  }
}

function isValidFileType(file) {
  const allowedTypes = [
    "video/mp4",
    "video/avi",
    "video/quicktime",
    "video/x-matroska",
  ];
  return (
    allowedTypes.includes(file.type) ||
    file.name.toLowerCase().match(/\.(mp4|avi|mov|mkv)$/)
  );
}

function displayFileInfo(file) {
  fileName.textContent = file.name;
  fileInfo.style.display = "block";
  uploadArea.style.padding = "30px 20px";
}

function analyzeVideo() {
  const file = fileInput.files[0];
  if (!file) {
    showError("Please select a file first");
    return;
  }

  // Show loading, hide other sections
  loadingSection.style.display = "block";
  resultsSection.style.display = "none";
  errorSection.style.display = "none";
  analyzeBtn.disabled = true;

  const formData = new FormData();
  formData.append("file", file);

  fetch("/upload", {
    method: "POST",
    body: formData,
  })
    .then((response) => response.json())
    .then((data) => {
      if (data.success) {
        displayResults(data);
      } else {
        showError(data.error || "Analysis failed");
      }
    })
    .catch((error) => {
      console.error("Error:", error);
      showError("Network error. Please try again.");
    })
    .finally(() => {
      loadingSection.style.display = "none";
      analyzeBtn.disabled = false;
    });
}

function displayResults(data) {
  const results = data.results;
  const isReal = results.avg_score > 0.5;
  const confidence = isReal ? results.real_confidence : results.fake_confidence;

  // Update result header
  resultHeader.innerHTML = `
        <h2><i class="fas fa-video"></i> Analysis Results - ${
          data.filename
        }</h2>
        <div class="confidence-badge ${isReal ? "real" : "fake"}">
            ${isReal ? "REAL CONTENT" : "DEEPFAKE DETECTED"}
        </div>
    `;

  // Update result details
  resultValue.textContent = isReal ? "Real Video" : "Deepfake";
  resultValue.style.color = isReal ? "#28a745" : "#dc3545";

  confidenceValue.textContent = `${confidence.toFixed(1)}%`;
  confidenceValue.style.color = isReal ? "#28a745" : "#dc3545";

  framesValue.textContent = results.frames.length;

  // Update visualization
  visualizationImg.src = data.visualization;

  // Show results section
  resultsSection.style.display = "block";

  // Scroll to results
  resultsSection.scrollIntoView({ behavior: "smooth" });

  // Log detailed results to console
  console.log("🔍 Frame Scores:", results.predictions);
  console.log("📊 Average Score:", results.avg_score);
  console.log("🎯 Result:", results.result);
}

function showError(message) {
  errorMessage.textContent = message;
  errorSection.style.display = "block";
  resultsSection.style.display = "none";
  loadingSection.style.display = "none";

  // Scroll to error
  errorSection.scrollIntoView({ behavior: "smooth" });
}

function resetUpload() {
  fileInput.value = "";
  fileInfo.style.display = "none";
  uploadArea.style.padding = "60px 20px";
  resultsSection.style.display = "none";
  errorSection.style.display = "none";
}

// Add some interactive features
document.addEventListener("DOMContentLoaded", function () {
  // Add some helpful tips
  console.log("🚀 DeepFake Detection System Ready");
  console.log("📧 Upload a video file to analyze for deepfake content");
});
