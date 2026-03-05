import json
import os
import sys
import time
import datetime
import argparse
from PIL import Image, ImageFile
import numpy as np
import logging
from typing import Any, Dict, List, Optional

# Fix for OpenMP/libgomp complaining about invalid OMP_NUM_THREADS.
# IMPORTANT: must run before importing libraries (e.g., torch) that may load libgomp.
_omp = os.environ.get("OMP_NUM_THREADS")
if _omp is None or (not str(_omp).isdigit()) or int(_omp) <= 0:
    os.environ["OMP_NUM_THREADS"] = "1"

import torch
from torch.utils.data import Dataset, DataLoader

# --- 1. Setup Repo Path for Custom Model Import ---
# This ensures we load the InternVLChatModel definition that includes the FEM module.
REPO_PATH = "/root/autodl-tmp/InternVL/internvl_chat_gpt_oss"
if REPO_PATH not in sys.path:
    sys.path.insert(0, REPO_PATH)

try:
    from internvl.model.internvl_chat import InternVLChatConfig, InternVLChatModel
    from internvl.train.dataset import build_transform, dynamic_preprocess
    from internvl.model.internvl_chat.modeling_intern_vit import has_flash_attn as vit_has_flash_attn
except ImportError as e:
    print(f"Error importing implementation from {REPO_PATH}: {e}")
    sys.exit(1)

from transformers import AutoTokenizer, AutoConfig
# NLTK and Metrics
import nltk
from nltk.translate.meteor_score import meteor_score

# Try importing pycocoevalcap scorers
try:
    from pycocoevalcap.bleu.bleu import Bleu as CocoBleu
    from pycocoevalcap.cider.cider import Cider as CocoCider
    from pycocoevalcap.rouge.rouge import Rouge as CocoRouge
    _HAVE_COCOEVALCAP = True
except ImportError:
    _HAVE_COCOEVALCAP = False
    print(
        "Warning: pycocoevalcap not installed. Will use fallback BLEU/ROUGE-L; CIDEr will be skipped. "
        "Install with: pip install pycocoevalcap"
    )

"""
python /root/eval_custom_internvl.py \
  --model_path /root/autodl-tmp/checkpoint-313 \
  --data_jsonl /root/autodl-tmp/swift/train-set/swift_format.jsonl \
  --output_dir /root/autodl-tmp/swift/eval/results \
  --max_samples 1000 \
  --image_size 448 \
  --batch_size 32 \
  --max_new_tokens 8192 \
  --use_flash_attn 1
"""

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True

logger = logging.getLogger(__name__)

class DualLogger(object):
    def __init__(self, filename, stream):
        self.terminal = stream
        self.log = open(filename, "a", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

def setup_nltk():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        print("Downloading nltk punkt...")
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        print("Downloading nltk wordnet (for METEOR)...")
        try:
            nltk.download('wordnet', quiet=True)
            nltk.download('omw-1.4', quiet=True)
        except Exception as e:
            print(f"Warning: failed to download wordnet; METEOR may be 0. Error: {e}")

def load_dataset(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Error decoding line: {e}")
    return data

def calculate_metrics(predictions, references):
    """
    Calculate BLEU-1,2,3,4, ROUGE-L, CIDEr, and METEOR.
    """
    print("Calculating metrics...")
    
    gts = {}
    res = {}
    meteor_scores = []
    
    for i, (pred, ref) in enumerate(zip(predictions, references)):
        # Normalize simple spaces
        ref = ref.strip()
        pred = pred.strip()
        
        # METEOR
        try:
            ref_tokens = nltk.word_tokenize(ref)
            pred_tokens = nltk.word_tokenize(pred)
            # Create lists for meteor_score (requires list of references, list of hypothesis tokens)
            meteor_scores.append(meteor_score([ref_tokens], pred_tokens))
        except Exception:
            meteor_scores.append(0.0)

        gts[i] = [ref]
        res[i] = [pred]
    
    metrics = {}

    if _HAVE_COCOEVALCAP:
        # BLEU-1..4
        try:
            bleu_scorer = CocoBleu(4)
            bleu_scores, _ = bleu_scorer.compute_score(gts, res)
            for j, score in enumerate(bleu_scores):
                metrics[f'BLEU-{j+1}'] = float(score)
        except Exception as e:
            print(f"BLEU error: {e}")

        # ROUGE-L
        try:
            rouge_scorer = CocoRouge()
            rouge_score, _ = rouge_scorer.compute_score(gts, res)
            metrics['ROUGE-L'] = float(rouge_score)
        except Exception as e:
            print(f"ROUGE error: {e}")

        # CIDEr
        try:
            cider_scorer = CocoCider()
            cider_score, _ = cider_scorer.compute_score(gts, res)
            metrics['CIDEr'] = float(cider_score)
        except Exception as e:
            print(f"CIDEr error: {e}")

    else:
        # Fallback metrics (no pycocoevalcap)
        # BLEU-1..4 via NLTK
        try:
            from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
            smoothie = SmoothingFunction().method1
            refs_tok = [[nltk.word_tokenize(ref.strip())] for ref in references]
            hyps_tok = [nltk.word_tokenize(pred.strip()) for pred in predictions]
            weights_list = [
                (1.0, 0.0, 0.0, 0.0),
                (0.5, 0.5, 0.0, 0.0),
                (1/3, 1/3, 1/3, 0.0),
                (0.25, 0.25, 0.25, 0.25),
            ]
            for n, weights in enumerate(weights_list, start=1):
                metrics[f'BLEU-{n}'] = float(
                    corpus_bleu(refs_tok, hyps_tok, weights=weights, smoothing_function=smoothie)
                )
        except Exception as e:
            print(f"BLEU fallback error: {e}")

        # ROUGE-L via token-level LCS F1
        try:
            def _lcs_len(a, b):
                if not a or not b:
                    return 0
                if len(a) < len(b):
                    short, long_ = a, b
                else:
                    short, long_ = b, a
                prev = [0] * (len(short) + 1)
                for tok in long_:
                    cur = [0]
                    for j, stok in enumerate(short, start=1):
                        if tok == stok:
                            cur.append(prev[j - 1] + 1)
                        else:
                            cur.append(max(prev[j], cur[-1]))
                    prev = cur
                return prev[-1]

            rouge_l_f1 = []
            for pred, ref in zip(predictions, references):
                ref_t = nltk.word_tokenize(ref.strip())
                pred_t = nltk.word_tokenize(pred.strip())
                lcs = _lcs_len(ref_t, pred_t)
                if lcs == 0:
                    rouge_l_f1.append(0.0)
                    continue
                prec = lcs / max(len(pred_t), 1)
                rec = lcs / max(len(ref_t), 1)
                rouge_l_f1.append((2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0)
            metrics['ROUGE-L'] = float(np.mean(rouge_l_f1)) if rouge_l_f1 else 0.0
        except Exception as e:
            print(f"ROUGE-L fallback error: {e}")

        metrics['CIDEr'] = None

    # METEOR
    if meteor_scores:
        metrics['METEOR'] = np.mean(meteor_scores)

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate Custom InternVL (with FEM) using HF Inference")
    parser.add_argument("--model_path", type=str, default="/root/autodl-tmp/InternVL3_5-4B", 
                        help="Path to the model checkpoint (containing weights)")
    parser.add_argument("--data_jsonl", type=str, default="/root/autodl-tmp/swift/train-set/swift_format.jsonl", 
                        help="Path to the dataset")
    parser.add_argument("--output_dir", type=str, default="evaluation_results", help="Path to save results")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to evaluate") 
    parser.add_argument("--image_size", type=int, default=448, help="Input resolution")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for generation (uses batch_chat)")
    parser.add_argument("--max_new_tokens", type=int, default=256, help="Max new tokens for generation")
    parser.add_argument(
        "--use_flash_attn",
        type=int,
        default=1,
        help="Whether to enable FlashAttention where supported (1=yes, 0=no).",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader workers for image decode/transform prefetch. 0 keeps current single-process loop.",
    )
    parser.add_argument(
        "--pin_memory",
        type=int,
        default=1,
        help="DataLoader pin_memory (1=yes, 0=no). Helps CPU->GPU transfer when using num_workers>0.",
    )
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=2,
        help="DataLoader prefetch_factor (only used when num_workers>0).",
    )
    parser.add_argument(
        "--persistent_workers",
        type=int,
        default=1,
        help="DataLoader persistent_workers (only used when num_workers>0).",
    )
    # Default dynamic to FALSE to match training defaults unless specified
    parser.add_argument("--dynamic", action="store_true", help="Enable dynamic resolution")
    parser.add_argument("--max_num", type=int, default=12, help="Max dynamic patches")

    args = parser.parse_args()
    
    # Setup Logger
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = os.path.join(args.output_dir, f"eval_log_{timestamp}.txt")
    sys.stdout = DualLogger(log_filename, sys.stdout)
    setup_nltk()

    print(f"Model Path: {args.model_path}")
    print(f"Dataset Path: {args.data_jsonl}")
    print(f"Args: {args}")

    # Small inference speed knobs
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision('high')
    except Exception:
        pass

    # 1. Load Tokenizer & Config
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Ensure config corresponds to what InternVL expects
    # We load config from checkpoint but instantiate CLASS from repo
    print("Loading Config...")
    config = InternVLChatConfig.from_pretrained(args.model_path)
    # Sync args
    config.force_image_size = args.image_size
    config.vision_config.image_size = args.image_size
    
    # 2. Load Custom Model
    print("Loading Custom InternVL Model (with FEM support)...")
    # Force use of local class definition
    t0 = time.time()
    model = InternVLChatModel.from_pretrained(
        args.model_path,
        config=config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=bool(int(args.use_flash_attn)),
    )
    print(f"Loaded checkpoint into CPU RAM in {time.time() - t0:.1f}s")

    t1 = time.time()
    model = model.cuda().eval()
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    print(f"Moved model to CUDA in {time.time() - t1:.1f}s")

    # Flash-attn diagnostics
    try:
        print(f"FlashAttention2 detected by InternViT: {bool(vit_has_flash_attn)}")
    except Exception:
        pass
    try:
        vis_fa = getattr(model.vision_model, 'use_flash_attn', None)
        print(f"Vision use_flash_attn (runtime): {vis_fa}")
    except Exception:
        pass
    try:
        # If LoRA/PEFT wraps language_model, config may be nested.
        lm_cfg = getattr(model.language_model, 'config', None)
        if lm_cfg is None and hasattr(model.language_model, 'base_model'):
            lm_cfg = getattr(model.language_model.base_model, 'config', None)
        attn_impl = getattr(lm_cfg, '_attn_implementation', None)
        print(f"LLM _attn_implementation: {attn_impl}")
    except Exception:
        pass

    # Verify FEM
    if hasattr(model, 'fem_module'):
        print("✅ FEM Module detected in model structure.")
    else:
        print("⚠️ Warning: FEM Module NOT found in model structure. Check imports.")

    # 3. Load Dataset
    print("Loading dataset...")
    full_data = load_dataset(args.data_jsonl)
    
    valid_data = []
    for item in full_data:
        images = item.get('images', [])
        messages = item.get('messages', [])
        if images and messages and messages[0]['role'] == 'user':
             valid_data.append(item)
    
    print(f"Found {len(valid_data)} valid samples.")
    if args.max_samples:
        valid_data = valid_data[:args.max_samples]
        print(f"Evaluating on first {len(valid_data)} samples.")

    # 4. Inference Loop
    generated_texts = []
    reference_texts = []
    
    # Prep transform
    transform = build_transform(is_train=False, input_size=args.image_size)

    from tqdm import tqdm
    print("Starting Inference...")
    
    generation_config = dict(
        max_new_tokens=int(args.max_new_tokens),
        do_sample=False,
        num_beams=1,
        pad_token_id=tokenizer.eos_token_id,
    )

    bs = max(int(args.batch_size), 1)
    shown = 0

    def _run_one_batch(batch_items: List[Dict[str, Any]]):
        nonlocal shown
        if not batch_items:
            return
        questions = [x['prompt'] for x in batch_items]
        refs = [x['ref'] for x in batch_items]
        pixel_values_chunks = [x['pixel_values'] for x in batch_items]
        num_patches_list = [x['num_patches'] for x in batch_items]
        pixel_values_cat = torch.cat(pixel_values_chunks, dim=0).contiguous().to(torch.bfloat16).cuda(non_blocking=True)
        with torch.inference_mode():
            responses = model.batch_chat(
                tokenizer=tokenizer,
                pixel_values=pixel_values_cat,
                questions=questions,
                generation_config=generation_config,
                num_patches_list=num_patches_list,
            )
        generated_texts.extend(responses)
        reference_texts.extend(refs)
        if shown < 3:
            for q, r, g in zip(questions, refs, responses):
                if shown >= 3:
                    break
                print(f"\n[Sample {shown}]")
                print(f"Prompt: {q[:100]}...")
                print(f"Ref:    {r[:100]}...")
                print(f"Gen:    {g[:100]}...")
                shown += 1

    class _SwiftEvalDataset(Dataset):
        def __init__(self, items, transform, args):
            self.items = items
            self.transform = transform
            self.args = args

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx: int) -> Optional[Dict[str, Any]]:
            item = self.items[idx]
            try:
                image_path = item['images'][0]
                if not os.path.exists(image_path):
                    cand = os.path.join("/", image_path.lstrip("/"))
                    if os.path.exists(cand):
                        image_path = cand
                    else:
                        return None

                image = Image.open(image_path).convert("RGB")
                if self.args.dynamic:
                    pil_images = dynamic_preprocess(
                        image,
                        min_num=1,
                        max_num=self.args.max_num,
                        image_size=self.args.image_size,
                        use_thumbnail=True,
                    )
                else:
                    pil_images = [image]

                pixel_values = torch.stack([self.transform(im) for im in pil_images])
                prompt = item['messages'][0]['content']
                ref = ""
                for msg in item.get('messages', []):
                    if msg.get('role') == 'assistant':
                        ref = msg.get('content', '')
                        break
                return {
                    'pixel_values': pixel_values,
                    'num_patches': int(pixel_values.size(0)),
                    'prompt': prompt,
                    'ref': ref,
                }
            except Exception:
                return None

    def _collate_keep(batch: List[Optional[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        return [x for x in batch if x is not None]

    if int(args.num_workers) > 0:
        ds = _SwiftEvalDataset(valid_data, transform=transform, args=args)
        loader = DataLoader(
            ds,
            batch_size=bs,
            shuffle=False,
            num_workers=int(args.num_workers),
            collate_fn=_collate_keep,
            pin_memory=bool(int(args.pin_memory)),
            prefetch_factor=int(args.prefetch_factor),
            persistent_workers=bool(int(args.persistent_workers)),
        )
        total_batches = (len(valid_data) + bs - 1) // bs
        for batch_items in tqdm(loader, total=total_batches):
            if not batch_items:
                continue
            _run_one_batch(batch_items)
    else:
        batch_items: List[Dict[str, Any]] = []
        for i, item in tqdm(enumerate(valid_data), total=len(valid_data)):
            try:
                image_path = item['images'][0]
                if not os.path.exists(image_path):
                    cand = os.path.join("/", image_path.lstrip("/"))
                    if os.path.exists(cand):
                        image_path = cand
                    else:
                        print(f"Warning: Image not found {image_path}, skipping.")
                        continue

                image = Image.open(image_path).convert("RGB")
                if args.dynamic:
                    pil_images = dynamic_preprocess(
                        image,
                        min_num=1,
                        max_num=args.max_num,
                        image_size=args.image_size,
                        use_thumbnail=True,
                    )
                else:
                    pil_images = [image]

                pixel_values = torch.stack([transform(im) for im in pil_images])
                prompt = item['messages'][0]['content']
                ref = ""
                for msg in item['messages']:
                    if msg['role'] == 'assistant':
                        ref = msg['content']
                        break

                batch_items.append({
                    'pixel_values': pixel_values,
                    'num_patches': int(pixel_values.size(0)),
                    'prompt': prompt,
                    'ref': ref,
                })

                if len(batch_items) >= bs:
                    _run_one_batch(batch_items)
                    batch_items.clear()

            except Exception as e:
                print(f"Error processing sample {i}: {e}")
                import traceback
                traceback.print_exc()
                continue

        if batch_items:
            _run_one_batch(batch_items)

    # 5. Metrics / Save
    if generated_texts:
        metrics = calculate_metrics(generated_texts, reference_texts)
        print("\n" + "="*30)
        print("Evaluation Results:")
        print(f"Model: {args.model_path}")
        print(f"Samples: {len(generated_texts)}")
        for k, v in metrics.items():
            if v is None:
                print(f"{k}: N/A")
            else:
                print(f"{k}: {float(v):.4f}")
        print("="*30)

        res_json = os.path.join(args.output_dir, f"results_{timestamp}.json")
        try:
            with open(res_json, "w", encoding='utf-8') as f:
                payload = {
                    "metrics": metrics,
                    "dataset": args.data_jsonl,
                    "args": vars(args),
                }
                payload["samples"] = [
                    {"id": i, "pred": p, "ref": r}
                    for i, (p, r) in enumerate(zip(generated_texts, reference_texts))
                ]
                json.dump(payload, f, ensure_ascii=False, indent=2)
            print(f"Detailed results saved to {res_json}")
        except Exception as e:
            print(f"Error saving results: {e}")
    else:
        print("No predictions generated.")

if __name__ == "__main__":
    main()