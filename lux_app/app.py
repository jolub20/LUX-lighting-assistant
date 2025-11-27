#!/usr/bin/env python3
"""
LUX Lighting Advisor — Hugging Face Version
Classifier + Automatic LUX Advice + Chatbot (OpenRouter)
"""

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image, ImageDraw, ImageFont
import gradio as gr
from pathlib import Path
import numpy as np
import requests
import json
import os

# ============================================================
# MODEL LOADING (CPU-safe)
# ============================================================

MODEL_PATH = Path("lighting_classifier_model.pth")  # Copy model into repo
device = torch.device("cpu")

print("Loading classifier model...")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)

checkpoint = torch.load(MODEL_PATH, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)
model.eval()

CLASS_NAMES = checkpoint['class_names']
TEST_ACCURACY = checkpoint['test_accuracy']
print(f"Model loaded (HF Test Accuracy: {TEST_ACCURACY:.1%})")

# ============================================================
# IMAGE TRANSFORMS
# ============================================================

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ============================================================
# LIGHTING CLASSIFIER
# ============================================================

def predict_lighting(image):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    pred_class = CLASS_NAMES[predicted.item()]
    conf_score = confidence.item()
    all_probs = {CLASS_NAMES[i]: probs[0][i].item() for i in range(len(CLASS_NAMES))}

    return pred_class, conf_score, all_probs

# ============================================================
# IMAGE ANNOTATION
# ============================================================

def create_annotated_image(image, pred_class, confidence):
    img_annotated = image.copy()
    draw = ImageDraw.Draw(img_annotated)

    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except:
        font = ImageFont.load_default()

    draw.rectangle([(0, 0), (image.width, 80)], fill=(0, 0, 0, 180))
    draw.text((20, 20), f"{pred_class.upper()} ({confidence:.0%})", fill="white", font=font)
    return img_annotated

# ============================================================
# LUX SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are LUX, a professional photography & videography lighting expert.
Explain lighting concepts simply, accurately, and based on real cinematography principles.
Use real techniques: 3-point lighting, diffusion, inverse-square law, fill ratios, color temp.
Whenever classifier context is provided:
• Give a lighting verdict (underexposed / overexposed / well lit)
• Explain WHY the lighting looks like that
• Explain HOW to fix it with detailed steps
"""

# ============================================================
# OPENROUTER HEADERS (HF SAFE)
# ============================================================

def get_headers():
    return {
        "Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY')}",  # From HF secrets
        "X-API-Key": os.getenv("OPENROUTER_API_KEY"),
        "Content-Type": "application/json",
        "HTTP-Referer": "*",
        "X-Title": "LUX Lighting Advisor"
    }

# ============================================================
# OPENROUTER CHAT FUNCTION
# ============================================================

def call_lux_llm(history, user_message, classifier_context):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if classifier_context:
        messages.append({"role": "assistant", "content": f"(Lighting analysis: {classifier_context})"})

    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=get_headers(),
            data=json.dumps({
                "model": "openai/gpt-oss-20b:free",
                "messages": messages,
                "max_tokens": 350,
                "temperature": 0.7
            })
        )
        result = response.json()

        if "choices" in result:
            reply = result["choices"][0]["message"]["content"]
        else:
            reply = f"⚠️ Unexpected response: {json.dumps(result, indent=2)}"

    except Exception as e:
        reply = f"⚠️ LUX error: {str(e)}"

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": reply})
    return history

# ============================================================
# AUTO-VERDICT
# ============================================================

def auto_lux_response(classifier_context, verdict):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "assistant", "content": f"(Lighting analysis: {classifier_context})"},
        {"role": "user", "content": f"Give the lighting verdict and explain how to fix it. Verdict: {verdict}."}
    ]

    try:
        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers=get_headers(),
            data=json.dumps({
                "model": "openai/gpt-oss-20b:free",
                "messages": messages,
                "max_tokens": 350,
                "temperature": 0.7
            })
        )
        result = response.json()

        if "choices" in result:
            return [{"role": "assistant", "content": result["choices"][0]["message"]["content"]}]
        else:
            return [{"role": "assistant", "content": f"⚠️ Unexpected response: {json.dumps(result, indent=2)}"}]

    except Exception as e:
        return [{"role": "assistant", "content": f"⚠️ Error generating verdict: {str(e)}"}]

# ============================================================
# HF-FRIENDLY ANALYZER
# ============================================================

def analyze_setup(image, description):
    if image is None:
        return None, "Upload an image!", "", ""

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    pred_class, confidence, all_probs = predict_lighting(image)
    annotated = create_annotated_image(image, pred_class, confidence)

    context_summary = (
        f"{pred_class.upper()} detected with {confidence:.1%}. "
        f"Probabilities: {all_probs}"
    )

    report = f"# 🎬 Lighting Report\n\nPrediction: **{pred_class.upper()}**, confidence {confidence:.1%}\n"

    return annotated, report, context_summary, pred_class

# ============================================================
# GRADIO INTERFACE
# ============================================================

with gr.Blocks(title="LUX Lighting Advisor (HF)") as demo:

    classifier_context = gr.State("")
    verdict_state = gr.State("")

    chatbot_box = gr.Chatbot(label="LUX Chatbot", type="messages")

    with gr.Tab("📸 Lighting Analyzer"):
        img_input = gr.Image(type="pil")
        desc_input = gr.Textbox(label="Description (optional)")
        annotated_output = gr.Image()
        report_output = gr.Markdown()
        analyze_btn = gr.Button("Analyze")

        analyze_btn.click(
            analyze_setup,
            inputs=[img_input, desc_input],
            outputs=[annotated_output, report_output, classifier_context, verdict_state]
        ).then(
            auto_lux_response,
            inputs=[classifier_context, verdict_state],
            outputs=[chatbot_box]
        )

    with gr.Tab("💬 Chat with LUX"):
        user_msg = gr.Textbox(label="Ask a question...")
        send_btn = gr.Button("Send")

        send_btn.click(
            call_lux_llm,
            inputs=[chatbot_box, user_msg, classifier_context],
            outputs=[chatbot_box]
        )

demo.launch()
