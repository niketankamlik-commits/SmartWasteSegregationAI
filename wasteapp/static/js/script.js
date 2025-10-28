const dropArea = document.getElementById("drop-area");
const fileInput = document.getElementById("image");
const previewContainer = document.getElementById("preview-container");
const previewImage = document.getElementById("preview");
const loadingDiv = document.getElementById("loading");
const resultDiv = document.getElementById("result");

// Highlight drop area on drag
dropArea.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropArea.classList.add("border-blue-500");
});

dropArea.addEventListener("dragleave", (e) => {
    dropArea.classList.remove("border-blue-500");
});

// Drop file
dropArea.addEventListener("drop", (e) => {
    e.preventDefault();
    dropArea.classList.remove("border-blue-500");
    const file = e.dataTransfer.files[0];
    handleFile(file);
});

// Click to select file
dropArea.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    handleFile(file);
});

// Paste image
document.addEventListener("paste", (e) => {
    const items = e.clipboardData.items;
    for (let i = 0; i < items.length; i++) {
        if (items[i].type.indexOf("image") !== -1) {
            const file = items[i].getAsFile();
            handleFile(file);
        }
    }
});

// Handle file upload
function handleFile(file) {
    if (!file) return;

    // Hide drag & drop area
    dropArea.classList.add("hidden");

    // Show preview
    previewImage.src = URL.createObjectURL(file);
    previewContainer.classList.remove("hidden");

    // Send file for prediction
    predict(file);
}

// Send file to backend
async function predict(file) {
    const formData = new FormData();
    formData.append("image", file);

    loadingDiv.classList.remove("hidden");
    resultDiv.innerHTML = '';

    try {
        const response = await fetch("/api/predict/", { method: "POST", body: formData });
        loadingDiv.classList.add("hidden");

        if (!response.ok) {
            const errorData = await response.json();
            resultDiv.innerHTML = `<p class="text-red-400">Error: ${errorData.error || "Something went wrong"}</p>`;
            return;
        }

        const data = await response.json();
        resultDiv.innerHTML = `<p class="text-green-400 font-bold">${data.prediction}</p>`;
    } catch (err) {
        loadingDiv.classList.add("hidden");
        resultDiv.innerHTML = '<p class="text-red-400">Error sending request</p>';
        console.error(err);
    }
}
