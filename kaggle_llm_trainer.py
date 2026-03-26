"""
INSTRUCCIONES PARA KAGGLE:
1. Crea un nuevo Notebook en Kaggle.
2. En la derecha, activa "ACCELERATOR: GPU T4 x2" y "INTERNET: ON".
3. Sube tu carpeta 'src/' como un Dataset de Kaggle o clona tu GitHub.
4. Pega este código y ejecútalo.
"""

import os
import sys
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Asumiendo que subiste tu código como dataset a Kaggle
# sys.path.insert(0, '/kaggle/input/tu-dataset-arc/src') 

# from src.perceiver import SemanticPerceiver
# from src.ensemble import grids_equal

print("🚀 INICIANDO KAGGLE LLM CODER - ANDES REASONER")

# 1. Cargar el LLM de código (Kaggle ofrece estos modelos gratis sin gastar tus \$50)
MODEL_ID = "google/gemma-2-2b-it" # Modelo muy rápido y bueno en Python
print(f"📥 Cargando modelo {MODEL_ID} en GPU...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, 
    device_map="auto", 
    torch_dtype=torch.float16
)

def generar_codigo_con_llm(prompt: str) -> str:
    """Le pide al LLM que escriba la función de Python."""
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    # Generar respuesta
    outputs = model.generate(
        **inputs, 
        max_new_tokens=256, 
        temperature=0.2, # Baja temperatura para código determinista
        do_sample=True
    )
    
    respuesta = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Extraer solo el bloque de código Python
    if "```python" in respuesta:
        codigo = respuesta.split("```python")[1].split("```")[0]
    else:
        # Fallback si el LLM no usa markdown
        codigo = respuesta
        
    return codigo.strip()

# Aquí en Kaggle iteraríamos sobre las tareas fallidas:
# perceiver = SemanticPerceiver()
# prompt = perceiver.generar_prompt_para_llm(task, task_id)
# codigo_python = generar_codigo_con_llm(prompt)
# print("El LLM escribió:\n", codigo_python)

print("✅ Configuración de LLM lista para iterar sobre ARC.")