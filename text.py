#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
if os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland" and "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys, json, time, argparse, datetime
from collections import deque, Counter
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import mediapipe as mp

mp_hands = mp.solutions.hands

# =====================================================
# 🔹 GROQ API Setup
# =====================================================
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
_groq_client = None
if GROQ_API_KEY:
    try:
        from groq import Groq
        _groq_client = Groq(api_key=GROQ_API_KEY)
        print("[Groq] ✅ API client ready")
    except Exception as e:
        print(f"[Groq] ❌ Init error: {e}")
        _groq_client = None
else:
    print("⚠️  GROQ_API_KEY not found in .env")

GROQ_MODELS = [
    "llama-3.1-8b-instant",
    "llama-3.1-70b-versatile",
    "mixtral-8x7b-32768",
    "gemma2-9b-it",
]

SYSTEM_CORRECTOR = (
    "You are an expert linguistic corrector for Indian Sign Language (ISL) gesture output. "
    "Infer the intended English meaning even if the text is phonetically distorted or grammatically broken. "
    "Fix spelling, spacing, grammar, capitalization, and punctuation. "
    "Return ONLY the corrected English sentence."
)

def groq_correct_text(raw_text: str) -> str:
    if not raw_text.strip() or _groq_client is None:
        return raw_text
    print(f"[Groq] → Correcting: {raw_text!r}")

    def _try(model_name):
        resp = _groq_client.chat.completions.create(
            model=model_name,
            temperature=0.2,
            max_tokens=200,
            messages=[
                {"role": "system", "content": SYSTEM_CORRECTOR},
                {"role": "user", "content": f"Input: {raw_text}\nOutput:"},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    for m in GROQ_MODELS:
        try:
            result = _try(m)
            if result:
                print(f"[Groq] ✅ {m}: {result}")
                return result
        except Exception as e:
            print(f"[Groq] ❌ {m} failed: {e}")
            continue
    return raw_text

# =====================================================
# 🔹 Utilities
# =====================================================
def top1(probs): i = int(np.argmax(probs)); return i, float(probs[i])
def majority(q): return Counter(q).most_common(1)[0][0] if q else None
def timestamp_str(): return datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# =====================================================
# 🔹 MediaPipe Hand Extractor
# =====================================================
class HandExtractor:
    def __init__(self, max_hands=2, det_conf=0.5, track_conf=0.5):
        self.h = mp_hands.Hands(False, max_hands, 1, det_conf, track_conf)
    def from_bgr(self, img):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        res = self.h.process(rgb)
        all_lm = []
        if res.multi_hand_landmarks:
            for hnd in res.multi_hand_landmarks[:2]:
                all_lm.append(np.array([[lm.x, lm.y, lm.z] for lm in hnd.landmark], np.float32))
        while len(all_lm) < 2:
            all_lm.append(np.zeros((21, 3), np.float32))
        lm = np.concatenate(all_lm)
        lm[:, 2] = np.clip(lm[:, 2], -0.2, 0.2) / 0.2
        return lm.flatten()

# =====================================================
# 🔹 MLP Model
# =====================================================
class MLP(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.LayerNorm(512), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(512, 256), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.net(x)

def load_ckpt(path, max_hands):
    ckpt = torch.load(path, map_location="cpu")
    classes = ckpt.get("classes")
    if not classes:
        with open(os.path.join(os.path.dirname(path), "label_map.json")) as f:
            idx2name = json.load(f)
        classes = [idx2name[str(i)] for i in sorted(map(int, idx2name))]
    model = MLP(21*max_hands*3, len(classes))
    model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
    model.eval()
    return model, classes

@torch.no_grad()
def predict_one(model, feat):
    x = torch.from_numpy(feat[None, :]).float()
    return F.softmax(model(x), dim=1).cpu().numpy()[0]

# =====================================================
# 🔹 Final Save and Exit
# =====================================================
def finalize_and_exit(cap, show_gui, final_text):
    save_path = f"isl_output_{timestamp_str()}.txt"
    try:
        with open(save_path, "w", encoding="utf-8") as f:
            f.write(final_text + "\n")
        print(f"\n📝 RAW Detected: {final_text}\n[SAVED] {save_path}")
    except Exception as e:
        print(f"[ERROR] Saving raw failed: {e}")

    corrected = groq_correct_text(final_text)
    corrected_path = os.path.splitext(save_path)[0] + "_corrected.txt"
    try:
        with open(corrected_path, "w", encoding="utf-8") as f:
            f.write(corrected + "\n")
        print(f"✅ Corrected: {corrected}\n[SAVED] {corrected_path}")
    except Exception as e:
        print(f"[ERROR] Saving corrected failed: {e}")

    if cap: cap.release()
    if show_gui: cv2.destroyAllWindows()
    sys.exit(0)

# =====================================================
# 🔹 Spelling Mode with Multiple Words & Digit Display
# =====================================================
def run_spell(args):
    print(f"[OK] Using checkpoint: {args.ckpt}")
    model, classes = load_ckpt(args.ckpt, args.max_hands)
    extractor = HandExtractor(args.max_hands)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened(): print("❌ Camera not found"); return

    win = "ISL Speller (Multi-word)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 960, 540)

    label_q, t_dwell = deque(maxlen=args.smooth), None
    state, target_len, word, sentence = "NUM", None, "", ""

    print("[INFO] SPACE = confirm word | ENTER = save+Groq | q = quit | b = backspace | r = reset")

    while True:
        ok, frame = cap.read()
        if not ok: continue
        frame = cv2.flip(frame, 1)
        feat = extractor.from_bgr(frame)
        probs = predict_one(model, feat)
        idx, p = top1(probs)
        cls = classes[idx]
        label_q.append(cls)
        mv = majority(label_q)

        # HUD
        cv2.putText(frame, f"STATE: {state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(frame, f"Sentence: {sentence}{word}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        if state == "NUM":
            cv2.putText(frame, f"Detected Digit: {mv}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (100,255,255), 2)
        elif state == "LETTERS":
            cv2.putText(frame, f"Word: {word} (target {target_len})", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,200), 2)

        # Logic
        if state == "NUM":
            if mv and mv.isdigit() and p > args.commit_conf:
                if t_dwell is None: t_dwell = time.time()
                elif (time.time()-t_dwell)*1000 > args.dwell_ms:
                    target_len = int(mv)
                    word = ""
                    state = "LETTERS"
                    label_q.clear()
                    t_dwell = None
            else:
                t_dwell = None

        elif state == "LETTERS":
            if mv and mv.isalpha() and p > args.commit_conf and (len(word) < (target_len or 9)):
                if t_dwell is None: t_dwell = time.time()
                elif (time.time()-t_dwell)*1000 > args.dwell_ms:
                    word += mv
                    label_q.clear()
                    t_dwell = None
            else:
                t_dwell = None

        # Display
        cv2.imshow(win, frame)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('r'):
            state, target_len, word, sentence = "NUM", None, "", ""
            label_q.clear(); t_dwell = None
        elif k == ord('b'):
            if word: word = word[:-1]
            elif sentence: sentence = sentence[:-1]
        elif k == ord(' '):  # confirm word
            if word:
                sentence += word + " "
                word = ""
                state, target_len = "NUM", None
        elif k in (10, 13):  # ENTER
            final_text = (sentence + word).strip()
            finalize_and_exit(cap, True, final_text)

# =====================================================
# 🔹 CLI
# =====================================================
def main():
    ap = argparse.ArgumentParser("ISL + Groq Auto-Corrector (Multi-word)")
    ap.add_argument("mode", choices=["spell"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--smooth", type=int, default=7)
    ap.add_argument("--commit_conf", type=float, default=0.6)
    ap.add_argument("--dwell_ms", type=int, default=550)
    ap.add_argument("--max_hands", type=int, default=2)
    args = ap.parse_args()
    if args.mode == "spell": run_spell(args)

if __name__ == "__main__":
    main()
