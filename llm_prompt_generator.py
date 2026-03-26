# llm_prompt_generator.py — Versión mejorada para Fase 6

FEW_SHOT_FAMILIES = """
Tarea ARC: Clasificación en Familia de Transformación

Ejemplo 1 [geometry_pure]:
Train: 3 pares, input 3x3, output 3x3, mismos colores, forma rotada 90°
Familia: geometry_pure
Razonamiento: "Dimensiones idénticas, colores idénticos, orientación cambia sistemáticamente"

Ejemplo 2 [scale_up]:
Train: 2 pares, input 3x3, output 6x6, mismos colores, patrón replicado 2x2
Familia: scale_up  
Razonamiento: "Output es exactamente 2x input en ambas dimensiones, contenido preservado"

Ejemplo 3 [color_remap]:
Train: 3 pares, input tiene {1,2,3}, output tiene {4,5,6}, objetos idénticos
Familia: color_remap
Razonamiento: "Estructura objeto-idéntica, solo paleta cambia consistentemente"

TAREA A CLASIFICAR:
{task_description}

Responde en formato:
FAMILIA: <nombre>
CONFIDENZA: <0-1>
RACIONAMIENTO: <una frase>
CANDIDATOS_CODIGO: <lista de 2-4 operaciones plausibles>
"""

def generar_prompt_clasificador(task, task_id):
    desc = perceiver.generar_prompt_para_llm(task, task_id)  # tu método actual
    return FEW_SHOT_FAMILIES.format(task_description=desc)