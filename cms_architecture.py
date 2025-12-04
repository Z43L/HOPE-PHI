import torch
import torch.nn as nn
import copy

class CMS_Block(nn.Module):
    """
    Continuum Memory System (CMS) basado en el paper Nested Learning.
    Reemplaza el MLP estándar por un sistema de dos ramas (Rápida/Lenta).
    
    Referencia: Section 7.1 y 7.3 del paper.
    """
    def __init__(self, original_mlp, config):
        super().__init__()
        
        # 1. Rama de Baja Frecuencia (Memoria Persistente)
        # Inicializada con pesos pre-entrenados 
        # Esta rama preserva el conocimiento general del lenguaje/código.
        self.slow_learner = original_mlp 
        
        # 2. Rama de Alta Frecuencia (Adaptación Rápida)
        # Inicializada también con pesos pre-entrenados para arranque rápido.
        # En un setup ideal, esta se actualizaría con un learning rate más alto.
        self.fast_learner = copy.deepcopy(original_mlp)
        
        # 3. Mecanismo de Agregación (Gating)
        # El paper sugiere una suma ponderada o función de agregación[cite: 883].
        # Usamos una puerta aprendible para decidir dinámicamente qué memoria usar.
        self.gate_proj = nn.Linear(config.hidden_size, 1, bias=True)
        
        # Dropout para evitar que las ramas colapsen en la misma función demasiado rápido
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        # Procesamiento paralelo (aprovecha tus 192GB VRAM y núcleos CUDA)
        slow_out = self.slow_learner(x)
        fast_out = self.fast_learner(x)
        
        # Calcular coeficiente de mezcla (alpha)
        # alpha cercano a 1 prioriza la memoria rápida (adaptación)
        # alpha cercano a 0 prioriza la memoria lenta (conocimiento base)
        alpha = torch.sigmoid(self.gate_proj(x))
        
        # Fusión de memorias
        output = alpha * fast_out + (1 - alpha) * slow_out
        return self.dropout(output)

def inject_cms_into_model(model):
    """
    Realiza la sustitución de capas MLP por CMS en el modelo cargado.
    """
    config = model.config
    print(f"Iniciando inyección de CMS en modelo {config.architectures}...")
    
    # Iteramos sobre todas las capas del Transformer
    for i, layer in enumerate(model.model.layers):
        # En Phi-3 y Llama, el bloque MLP suele llamarse 'mlp'
        if hasattr(layer, 'mlp'):
            original_mlp = layer.mlp
            # Sustitución quirúrgica
            layer.mlp = CMS_Block(original_mlp, config)
            print(f"  -> Capa {i}: MLP reemplazado por CMS (Dual-Branch).")
    
    return model