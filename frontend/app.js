const form = document.getElementById("form");
const audioInput = document.getElementById("audio");
const promptInput = document.getElementById("prompt");
const submitBtn = document.getElementById("submit");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const audioPlayer = resultEl.querySelector("audio");
const positionsEl = document.getElementById("positions");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  const file = audioInput.files[0];
  if (!file) return;

  const data = new FormData();
  data.append("audio", file);
  data.append("prompt", promptInput.value);

  submitBtn.disabled = true;
  resultEl.style.display = "none";
  statusEl.textContent = "Separating stems, placing sources, rendering… (this takes ~30s–2min)";

  try {
    const res = await fetch("/process", { method: "POST", body: data });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || "Request failed");
    }
    const json = await res.json();

    audioPlayer.src = json.output_url;
    positionsEl.textContent = JSON.stringify(json.positions, null, 2);
    resultEl.style.display = "block";
    statusEl.textContent = "Done. Listen on headphones for the full 3D effect.";
  } catch (err) {
    statusEl.textContent = "Error: " + err.message;
  } finally {
    submitBtn.disabled = false;
  }
});
