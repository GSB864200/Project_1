// Simple JavaScript for MNIST Digit Recognizer

// Show image preview when file is selected
function showPreview(event) {
  const file = event.target.files[0];
  const preview = document.getElementById("preview");
  
  if (file) {
    preview.src = URL.createObjectURL(file);
    preview.style.display = "block";
  } else {
    preview.style.display = "none";
  }
}

// Make prediction
async function predict() {
  const fileInput = document.getElementById("fileInput");
  const result = document.getElementById("result");
  
  // Check if file is selected
  if (!fileInput.files.length) {
    result.textContent = "⚠️ Please select a file first!";
    result.className = "error";
    return;
  }

  // Show loading message
  result.textContent = "🔄 Predicting...";
  result.className = "loading";

  // Prepare file for upload
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);

  try {
    // Send request to Flask server
    const response = await fetch("http://127.0.0.1:5000/predict", {
      method: "POST",
      body: formData
    });

    const data = await response.json();
    
    // Show result
    if (data.error) {
      result.textContent = "❌ " + data.error;
      result.className = "error";
    } else {
      const prediction = data.prediction;
      const confidence = data.confidence;
      result.textContent = `✅ Predicted Digit: ${prediction} (${confidence.toFixed(1)}% confident)`;
      result.className = "success";
    }
  } catch (error) {
    result.textContent = "❌ Server connection failed. Make sure Flask app is running!";
    result.className = "error";
  }
}

// Set up event listeners when page loads
document.getElementById("fileInput").addEventListener("change", showPreview);
document.getElementById("predictBtn").addEventListener("click", predict);