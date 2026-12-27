"""İngilizce sesleri Chatterbox Turbo (Resemble AI, MIT) ile üretir.

Ses örneği: ref_liam.wav (Kokoro-82M, hexgrad, Apache 2.0, am_liam sesiyle üretilmiş kısa konuşma).
Her metin en çok 8 tohumla denenir; Whisper metni doğru duyunca durulur, duymazsa en iyi deneme kalır.
Çıktı: <anahtar>.ogg (Opus 40k) ve index_<parça>.json (paketle.py'nin okuduğu biçim).

Kullanım: python uret_en_cb.py --metinler metinler.json --cikti ses_out --parca 3/20 --sure 18000
"""
import argparse, difflib, hashlib, importlib.util, json, os, re, subprocess, tempfile, time, unicodedata

import numpy as np
import soundfile as sf

# İlk doğru duyulanda durulur; ek tohumlar yalnız zor metinlerde kullanılır (tohumlar.txt varsa oradan)
TOHUMLAR = tuple(int(x) for x in os.environ.get("SES_TOHUMLAR", "").split(",") if x.strip()) or (7, 11, 13, 17, 19, 23, 29, 31)
SES_ADI = "cb_liam"
MODEL = "ResembleAI/chatterbox-turbo"
DOSYALAR = ("ve.safetensors", "conds.pt", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
            "tokenizer_config.json", "t3_turbo_v1.yaml", "s3gen_meanflow.safetensors", "t3_turbo_v1.safetensors")
# Türkçe isimler: Chatterbox fonem almıyor, okunuş yazımla verilir
ISIM = {"Ayşe": "Eye-sheh", "Mehmet": "Meh-met", "Zeynep": "Zay-nep", "Emre": "Em-reh", "Elif": "Eh-leef"}
_ilerleme = int(os.environ.get("ILERLEME_FD", "1"))


def rapor(s):
    os.write(_ilerleme, (s + "\n").encode())


def key(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def okunus(t):
    for w, r in ISIM.items():
        t = re.sub(rf"(?<!\w){w}(?!\w)", r, t)
    t = t.strip()
    if t[:1].islower():
        t = t[0].upper() + t[1:]
    if t[-1:] not in ".!?":
        t += "."                                      # tek kelime de düz, kapanan tonla okunsun
    return t


_sayi = None


def norm(s):
    global _sayi
    if _sayi is None:
        import inflect
        _sayi = inflect.engine()
    s = s.lower().replace(",", "")
    s = re.sub(r"\$(\d+)", r"\1 dollars", s)                                  # $10 → 10 dollars
    s = re.sub(r"(\d+)(st|nd|rd|th)\b", lambda m: " " + _sayi.number_to_words(_sayi.ordinal(m.group(1))) + " ", s)
    s = re.sub(r"\d+", lambda m: " " + _sayi.number_to_words(m.group(0)) + " ", s)
    s = s.replace("’", "'").replace("-", " ")
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))     # cliché → cliche
    s = re.sub(r"[^a-z' ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


_cmu = None


def sesler(w):
    """Kelimenin CMU sözlüğündeki okunuşları (vurgu dahil). Eş sesliler (hum/hum, waste/waist) aynı kümeyi verir."""
    global _cmu
    if _cmu is None:
        _cmu = {}
        sp = importlib.util.find_spec("cmudict")
        if sp and sp.origin:
            for l in open(os.path.join(os.path.dirname(sp.origin), "data", "cmudict.dict"), encoding="utf-8"):
                k, *f = l.split("#")[0].split()
                _cmu.setdefault(re.sub(r"\(\d+\)$", "", k), set()).add(" ".join(f))
    return _cmu.get(w, set())


def ayni_okunur(a, b):
    a, b = a.split(), b.split()
    return len(a) == len(b) and all(x == y or sesler(x) & sesler(y) for x, y in zip(a, b))


KISALTMA = [(r"\b(he|she|it|that|there|what|who|here|where)'s\b", r"\1 is"), (r"'re\b", " are"), (r"'ve\b", " have"),
            (r"'ll\b", " will"), (r"\bi'm\b", "i am"), (r"\bcannot\b", "can not"), (r"\bcan't\b", "can not"), (r"n't\b", " not"),
            (r"\balright\b", "all right"), (r"\benquir", "inquir")]


def birebir(hedef, duyulan):
    """Sıkı karşılaştırma: kelimesi kelimesine aynı mı? Kısaltma (he's = he is), bitişik yazım (light year = lightyear),
    eş sesliler ve yüzde işareti fark sayılmaz; Türkçe isimlerin yerinde ne duyulduğuna bakılmaz."""
    def sade(t):
        t = re.sub(r"\b60s\b", "sixties", t.replace("%", " percent ").replace("$", ""))
        t = norm(t)
        for a, b in KISALTMA:
            t = re.sub(a, b, t)
        return re.sub(r"\s+", " ", t.replace("'", "")).strip()
    a, b = sade(hedef), sade(duyulan)
    if a.replace(" ", "") == b.replace(" ", "") or ayni_okunur(a, b):
        return True
    adlar = [n for n in map(norm, ISIM) if n in a.split()]
    if not adlar:
        return False
    x, y = a.split(), b.split()
    if len(x) == len(y):
        return all(p in adlar or p == q or sesler(p) & sesler(q) for p, q in zip(x, y))
    kalip = "".join(r"[a-z]{2,14}" if p in adlar else re.escape(p) for p in x)
    return re.fullmatch(kalip, "".join(y)) is not None


SIKI = bool(os.environ.get("SES_SIKI"))


def benzerlik(hedef, duyulan):
    a, b = norm(hedef), norm(duyulan)
    if not a or ayni_okunur(a, b):
        return 1.0
    if len(a.split()) == 1:
        return 1.0 if b == a else 0.9 * difflib.SequenceMatcher(None, a, b).ratio()
    return difflib.SequenceMatcher(None, a, b).ratio()


def kirp_normalize(w, sr):
    w = np.asarray(w, dtype=np.float32)
    thr = 0.02 * float(np.abs(w).max() + 1e-9)
    nz = np.where(np.abs(w) > thr)[0]
    if len(nz):
        w = w[max(0, nz[0] - int(0.04 * sr)): nz[-1] + int(0.12 * sr)]
    rms = float(np.sqrt(np.mean(w ** 2)) + 1e-9)
    return w * min(0.09 / rms, 0.9 / (float(np.abs(w).max()) + 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metinler", required=True)
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--parca", default="0/1")
    ap.add_argument("--sure", default="0")
    ap.add_argument("--ref", default="ref_liam.wav")
    args = ap.parse_args()
    t0 = time.time()
    sure = float(args.sure)
    i, n = map(int, args.parca.split("/"))
    items = [it for j, it in enumerate(json.load(open(args.metinler, encoding="utf-8"))) if j % n == i]
    os.makedirs(args.cikti, exist_ok=True)

    import librosa, torch
    _load, _res = librosa.load, librosa.resample          # Chatterbox float32 bekliyor
    librosa.load = lambda *a, **k: (lambda r: (r[0].astype(np.float32), r[1]))(_load(*a, **k))
    librosa.resample = lambda *a, **k: _res(*a, **k).astype(np.float32)
    from huggingface_hub import hf_hub_download
    from chatterbox.tts_turbo import ChatterboxTurboTTS
    from faster_whisper import WhisperModel
    d = os.path.expanduser(os.environ.get("SES_CB_DIZIN", "~/cbmodel"))
    for f in DOSYALAR:
        if not os.path.exists(os.path.join(d, f)):
            hf_hub_download(MODEL, f, local_dir=d)
    tts = ChatterboxTurboTTS.from_local(d, "cpu")
    tts.prepare_conditionals(args.ref)
    asr = WhisperModel(os.environ.get("SES_EN_YARGIC", "large-v3-turbo"), device="cpu", compute_type="int8")
    sr = tts.sr
    print("model hazır", round(time.time() - t0), "sn", flush=True)

    index, tmp = {}, tempfile.mkdtemp()
    idx_path = os.path.join(args.cikti, f"index_{i}.json")
    for c, it in enumerate(items, 1):
        if sure and time.time() - t0 > sure:
            print("süre doldu", c - 1, "/", len(items), flush=True)
            break
        t, kind = it["t"], it["k"]
        # "v": okunuşu yazımından ayrılan yabancı sözler için modele verilecek yazım, "b": o zaman duyulması gerekenler
        k, say = key(t), okunus(it.get("v") or t)
        en_iyi = None
        for n_try, s in enumerate(TOHUMLAR, 1):
            try:
                torch.manual_seed(s)
                w = kirp_normalize(tts.generate(say).squeeze(0).numpy(), sr)
                w16 = librosa.resample(w, orig_sr=sr, target_sr=16000)
                h = " ".join(g.text for g in asr.transcribe(w16, language="en", beam_size=5,
                                                             condition_on_previous_text=False)[0]).strip()
            except Exception as e:  # noqa: BLE001
                print("hata", t, type(e).__name__, e, flush=True)
                continue
            p = max(benzerlik(b, h) for b in it.get("b") or [t])
            if SIKI:
                p = 1.0 if any(birebir(b, h) for b in it.get("b") or [t]) else min(p, 0.99)
            if not norm(re.sub("|".join(ISIM), " ", t)):
                p = 1.0                                       # yalnız Türkçe isim: Whisper yazamaz (Ayşe → Aisha)
            uzun = len(w) / sr > 1.5 + 0.11 * len(t)            # fazladan konuşma / sesler
            ok = (p >= (1.0 if SIKI or len(norm(t).split()) == 1 else 0.9)) and not uzun
            if uzun:
                p -= 0.3
            print(f"{c}/{len(items)} {n_try} {p:.2f} {'OK' if ok else '--'} | {t} → {h}", flush=True)
            if en_iyi is None or p > en_iyi[0]:
                en_iyi = (p, ok, w, h, n_try)
            if ok:
                break
        if en_iyi is None:
            continue
        p, ok, w, h, n_try = en_iyi
        sf.write(os.path.join(tmp, "a.wav"), w, sr)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", os.path.join(tmp, "a.wav"), "-ac", "1",
                        "-c:a", "libopus", "-b:a", "40k", "-application", "audio",
                        os.path.join(args.cikti, k + ".ogg")], check=True)
        index[k] = {"t": t, "v": say, "k": kind, "ok": bool(ok), "s": round(float(p), 3), "n": n_try, "h": h, "ses": SES_ADI}
        if c % 20 == 0:
            json.dump(index, open(idx_path, "w", encoding="utf-8"), ensure_ascii=False)
            rapor(f"{c}/{len(items)}  {sum(v['ok'] for v in index.values())} geçti  {(time.time() - t0) / 60:.0f} dk")
    json.dump(index, open(idx_path, "w", encoding="utf-8"), ensure_ascii=False)
    rapor(f"bitti {len(index)}/{len(items)}  {sum(v['ok'] for v in index.values())} geçti")


if __name__ == "__main__":
    main()
