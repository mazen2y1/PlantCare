# 🌿 PlantsCare — AI Plant Disease Classifier & Care Assistant

**PlantsCare** is an end-to-end AI web application that diagnoses plant leaf diseases from images and uses **Google Gemini** to turn the model's prediction into clear, actionable care or treatment advice.

 **Live App (Streamlit):** `[https://plantcare-cmeeezujeh4oz5jnnxo9aj.streamlit.app]`  
 **Model (Hugging Face):** [`mazen89/PlanetCare`] (https://huggingface.co/spaces/mazen89/PlantCare)

---

## How It Works (End-to-End Flow)

```text
[User uploads leaf image]
        │
        ▼
  Streamlit Web App (app.py)
        │  1. Sends image via gradio_client
        ▼
  Hugging Face Space (VGG16 + ZeroGPU)
        │  2. Returns predicted plant, condition & confidence
        ▼
  Google Gemini (gemini-3.1-flash-lite)
        │  3. Refines the output into tailored care tips / treatment steps
        ▼
[Final Diagnosis + Actionable Advice displayed to user]
```

1. **Upload:** The user uploads a leaf photo through the **Streamlit** web interface.
2. **Classify:** Streamlit sends the image to the fine-tuned **VGG16** model hosted on **Hugging Face Spaces** (`/predict` API).
3. **Refine & Advise:** Streamlit parses the model's raw label & confidence score, then sends the diagnosis to **Google Gemini (`gemini-3.1-flash-lite`)** to generate a clean, human-friendly response:
   * **If Healthy:** 3 concise care & prevention tips.
   * **If Diseased:** A 1-line disease summary + 3 actionable treatment steps.

---

## Model Training (Kaggle)

The classification model (`PlantsCareModel_1.0.pth`) was trained on **Kaggle** with CUDA GPU acceleration:

* **Dataset:** [New Plant Diseases Dataset (Augmented)](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset)
  * **38 classes** across 14 crops (Apple, Tomato, Potato, Corn, Grape, Peach, Pepper, Strawberry, etc.)
  * **70,295** training images & **17,572** validation images
* **Architecture:** Transfer learning with **VGG16** (pre-trained on ImageNet). Early feature layers were frozen while `features[24:]` and the final classifier layer (`Linear(4096, 38)`) were fine-tuned.
* **Training Setup:** `224×224` input | Batch Size: `64` | Optimizer: `Adam (lr=1e-4)` | Loss: `CrossEntropyLoss` | Epochs: `5`
* **Results:** **99.35% Train Accuracy** | **99.82% Validation Accuracy** (`Val Loss: 0.0056`).

---

## Where Everything Lives

* **Frontend & Orchestration:** Hosted on **Streamlit** (`app.py`) — handles image upload, calls the HF Space API, and passes the output to Gemini.
* **Inference Backend:** Hosted on **Hugging Face Spaces** (`mazen89/PlanetCare`) using **Gradio** and **ZeroGPU** (`@spaces.GPU`).
* **Training Environment:** Trained and evaluated on **Kaggle Notebooks**.

---

## Tech Stack

| Layer | Technologies |
| ----- | ----- |
| **Deep Learning** | PyTorch, Torchvision (VGG16) |
| **Training** | Kaggle Notebooks (CUDA GPU) |
| **Model Hosting** | Hugging Face Spaces, Gradio, ZeroGPU |
| **Web App** | Streamlit, `gradio_client` |
| **LLM Response Layer** | Google GenAI SDK (`gemini-3.1-flash-lite`) |

---

## Run Locally

```bash
git clone https://github.com/your-username/PlantsCare.git
cd PlantsCare

pip install streamlit python-dotenv gradio_client google-genai

GEMINI_API_KEY=your_gemini_api_key
HF_TOKEN=your_huggingface_token

streamlit run app.py
```

---

## Project Structure

```text
├── app.py                 # Streamlit app (HF Space API + Gemini response layer)
├── hf_space/
│   ├── app.py             # Gradio inference backend (Hugging Face Space)
│   └── requirements.txt   # Backend dependencies
└── notebook/              # Kaggle training notebook (VGG16 fine-tuning)
```