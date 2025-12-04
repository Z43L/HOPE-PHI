import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from datasets import load_dataset
from cms_architecture import inject_cms_into_model

# --- CONFIGURACIÓN PARA 8 HORAS ---
MODEL_ID = "microsoft/Phi-3-mini-4k-instruct"
DATASET_ID = "microsoft/orca-math-word-problems-200k" 

# Configuración de Hiperparámetros
BATCH_SIZE = 8  
GRAD_ACCUM = 4  
MAX_STEPS = 300 
SEQ_LENGTH = 4096 

def main():
    # 1. Carga del Modelo Base
    # FIX 1: Usamos 'sdpa' (PyTorch nativo) para evitar errores de FlashAttention
    # FIX 2: Eliminamos 'device_map="auto"' para compatibilidad con DDP/Accelerate
    print(">>> Cargando Phi-3-mini...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token 
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa", 
        # device_map="auto"  <--- ELIMINADO
    )

    # FIX 3: Desactivar caché para evitar conflictos con gradient checkpointing
    model.config.use_cache = False

    # 2. Inyección del Sistema CMS
    model = inject_cms_into_model(model)
    
    # Habilitar gradientes y checkpointing para ahorrar VRAM
    model.train()
    model.gradient_checkpointing_enable() 

    # 3. Preparación de Datos con LABELS
    print(">>> Preparando dataset...")
    dataset = load_dataset(DATASET_ID, split="train[:50000]") 
    
    def tokenize_function(examples):
        # Tokenización estándar
        result = tokenizer(
            examples["question"], 
            padding="max_length", 
            truncation=True, 
            max_length=SEQ_LENGTH
        )
        # FIX 4: Crear 'labels' copiando 'input_ids' para que el modelo calcule Loss
        result["labels"] = result["input_ids"].copy()
        return result
    
    # Procesamos y eliminamos columnas antiguas para limpiar
    train_dataset = dataset.map(
        tokenize_function, 
        batched=True, 
        remove_columns=["question", "answer"]
    )

    # 4. Configuración del Trainer
    training_args = TrainingArguments(
        output_dir="./hope-cms-specialist",
        overwrite_output_dir=True,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=1e-5, 
        weight_decay=0.01,
        bf16=True, 
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        max_steps=MAX_STEPS,
        warmup_ratio=0.05,
        optim="adamw_torch_fused",
        dataloader_num_workers=8,
        ddp_find_unused_parameters=False, # Optimización DDP
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )

    # 5. Ejecución
    print(">>> INICIANDO ENTRENAMIENTO CMS (8 HORAS)...")
    trainer.train()
    
    # 6. Guardado Final
    print(">>> Guardando modelo HOPE-CMS...")
    model.save_pretrained("./final_cms_model")
    tokenizer.save_pretrained("./final_cms_model")

if __name__ == "__main__":
    main()