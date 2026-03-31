# STDG-KT PyTorch Implementation

This package is a faithful engineering implementation of the paper's core idea: **Static-Temporal Dual Graph Knowledge Tracing (STDG-KT)**.

## File Structure

- `config.py`: experiment and model hyperparameters.
- `data_loader.py`: CSV loading, sequence construction, padding, and train/valid/test splitting.
- `graph_utils.py`: static knowledge graph construction from consecutive correct responses.
- `modules.py`: temporal encoder, decay gate, graph attention layer, and adaptive fusion.
- `model.py`: full STDG-KT model and multi-objective loss.
- `train.py`: end-to-end training and evaluation.

## Expected CSV Format

The code expects a CSV file with these columns:

- `student_id`
- `question_id`
- `skill_id`
- `correct` (0 or 1)
- `timestamp` (integer or sortable time index)

## Core Design Choices

This implementation follows the manuscript closely:

1. **Static Knowledge Graph (SKG)**  
   Built from consecutive correctly answered skill transitions.
2. **Dynamic Interaction Graph (DIG)**  
   Modeled through student-question-skill-response sequences with temporal encoding.
3. **Temporal Awareness**  
   Uses sinusoidal time encoding and a decay gate to simulate forgetting.
4. **Adaptive Feature Fusion**  
   Learns a soft gate between static and dynamic features.
5. **Multi-objective Loss**  
   Combines prediction loss, static-dynamic consistency loss, and temporal smoothness loss.

## Run

```bash
python train.py --data_path ./data/assist09.csv --output_dir ./runs/stdg_kt
```

## Notes

- The manuscript does not fully specify preprocessing details for ASSIST datasets, so the code uses a standard KT sequence pipeline.
- The dynamic graph is implemented in a sequence-aware manner for training efficiency.
- You can extend this code with ablation flags, noise robustness scripts, or a more explicit bipartite graph message-passing module.
