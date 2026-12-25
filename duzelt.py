"""Düzeltme turu: mevcut kısa sesleri sıkı denetimden (denetim.py) geçirir; geçemeyenleri yeni denemelerle
yeniden üretir ve en iyisini seçer. Mevcut ses denetimden geçerse dokunulmaz.

Kullanım: python duzelt.py --metinler m.json --mevcut <eski ogg klasörü> --ref ref.wav --cikti ses_out --parca i/n --sure s
Çıktı: yalnız değişen sesler (<anahtar>.ogg) + index_<i>.json (değişenler) + denetim_<i>.json (hepsinin sonucu)
"""
import argparse, json, os, shutil, subprocess, time

import numpy as np
import soundfile as sf
import torch

import denetim
import fonem
import tasiyici
import uret

TOHUMLAR = tuple(int(x) for x in os.environ.get("SES_TOHUMLAR", "131,137,139,149,151,157,163,167").split(","))
PLAN = os.environ.get("SES_PLAN", "1")           # 2: ikinci tur (ج için 'دْج' yazımı, iki hız, daha çok deneme)
ISARET = "ًٌٍَُِّْٰ"
KISA_UNLU = "َُِ"


def hileli(say):
    """ج'yi modele 'دْج' diye yazar (c sesi = d + j): yalnız önünde aynı kelimede ünlüyle biten bir harf varsa
    (تَجْرِبَة → تَدْجْرِبَة, مُتَزَوِّج → مُتَزَوِّدْج). Kelime başında ya da sükûnlu harften sonra araya ünlü girdiği
    için dokunulmaz. Denetim her zaman asıl metne göre yapılır."""
    out = []
    for i, ch in enumerate(say):
        if ch == "ج":
            j, kendi = i + 1, ""
            while j < len(say) and say[j] in ISARET:
                kendi += say[j]
                j += 1
            k, onceki = i - 1, ""
            while k >= 0 and say[k] in ISARET:
                onceki = say[k] + onceki
                k -= 1
            harf = say[k] if k >= 0 else " "
            bas = k <= 0 or not ("ء" <= say[k - 1] <= "ي" or say[k - 1] in ISARET)     # kelimenin ilk harfi mi
            unlu = any(m in KISA_UNLU for m in onceki) or (harf in "اىوي" and "ْ" not in onceki and not bas)
            if "ّ" not in kendi and "ء" <= harf <= "ي" and unlu:
                out.append("دْج")
                continue
        out.append(ch)
    return "".join(out)


def peltek_hile(say):
    """Kelime başındaki ث / ذ / ظ'yi modele şeddeli yazar (ثُلُث → ثُّلُث): peltek ses uzar, 's' / 'z' okunması
    zorlaşır. Denetim her zaman asıl metne göre yapılır."""
    out = []
    for w in say.split(" "):
        if w[:1] in "ثذظ" and "ّ" not in w[1:3]:
            w = w[0] + "ّ" + w[1:]
        out.append(w)
    return " ".join(out)


def denemeler(say, kind, plan=None):
    """[(tohum, örnek no, hile mi, tempo)]; plan: metnin kendi planı (yoksa turun planı)"""
    plan = plan or PLAN
    if plan == "3" and tasiyici.uygun_mu(say):        # taşıyıcı cümle: örnekler ve hile sırayla
        var = hileli(say) != say
        return [(s, 2 if n % 2 == 0 else 1, var and n % 4 in (0, 3), 1.0) for n, s in enumerate(TOHUMLAR)]
    if plan == "16":                                  # yeni metinler (0.32): önce düz okuma (12. plan), geçmezse
        var = hileli(say) != say                      # taşıyıcı cümle, peltek hilesi ve 32 adımlı denemeler
        pel = peltek_hile(say) != say
        tek = tasiyici.uygun_mu(say) and kind not in ("harf", "hece", "cumle")
        n1 = 4 if kind == "cumle" else 6
        out = []
        for n, s in enumerate(TOHUMLAR[:n1]):
            hile = "ج" in say and var and n % 2 == 0
            tempo = (1.0, 0.93, 0.86)[(n // 2) % 3]
            out.append((s, 4, hile, tempo, False))
        for n, s in enumerate(TOHUMLAR[n1:n1 + (8 if kind == "cumle" else 12)]):
            if pel and n % 2 == 1:
                hile = 2
            else:
                hile = "ج" in say and var and n % 4 in (0, 1)
            tempo = (1.0, 0.95, 0.9)[(n // 2) % 3]
            out.append((s, 4, hile, tempo, tek and n % 2 == 0, 32 if n % 2 == 0 else 16))
        return out
    if plan == "15":                                  # başta fazladan hece (أَمَفْتُوح): taşıyıcı cümle ile düz okuma sırayla
        var = hileli(say) != say
        tek = tasiyici.uygun_mu(say) and kind not in ("harf", "hece", "cumle")
        out = []
        for n, s in enumerate(TOHUMLAR[:16]):
            hile = "ج" in say and var and n % 4 in (0, 1)
            tempo = (1.0, 0.93, 0.86)[(n // 2) % 3]
            out.append((s, 4, hile, tempo, tek and n % 2 == 0))
        return out
    if plan == "14":                                  # yeni ses, 4. tur: 13'ün hileleri + yarı denemede 32 adım, başka tempolar
        var = hileli(say) != say
        pel = peltek_hile(say) != say
        t = TOHUMLAR[:24] if kind in ("harf", "hece") else TOHUMLAR[:10] if kind == "cumle" else TOHUMLAR[:16]
        tek = (tasiyici.uygun_mu(say) and kind not in ("harf", "hece", "cumle") and "ج" in say
               and not say.lstrip()[:1] in "عحغهخ")
        out = []
        for n, s in enumerate(t):
            if pel and n % 2 == 1:
                hile = 2
            else:
                hile = "ج" in say and var and n % 4 in (0, 1)
            tempo = (1.0, 0.95, 0.9)[(n // 2) % 3]
            out.append((s, 4, hile, tempo, tek and n % 3 == 2, 32 if n % 2 == 0 else 16))
        return out
    if plan == "13":                                  # yeni ses, geçemeyenler: çok tohum, peltek / ج hilesi, ج'de taşıyıcı
        var = hileli(say) != say
        pel = peltek_hile(say) != say
        t = TOHUMLAR[:24] if kind in ("harf", "hece") else TOHUMLAR[:10] if kind == "cumle" else TOHUMLAR[:16]
        # taşıyıcı yalnız ج'li tek kelimede (cümle içinde 'c' okunuyor); ع / ح / غ / ه ile başlayanda kesim bozuluyor
        tek = (tasiyici.uygun_mu(say) and kind not in ("harf", "hece", "cumle") and "ج" in say
               and not say.lstrip()[:1] in "عحغهخ")
        out = []
        for n, s in enumerate(t):
            if pel and n % 2 == 1:
                hile = 2                                  # baştaki ث / ذ / ظ şeddeli: peltek ses uzar
            else:
                hile = "ج" in say and var and n % 4 in (0, 1)
            tempo = (1.0, 0.93, 0.86)[(n // 2) % 3]
            out.append((s, 4, hile, tempo, tek and n % 3 == 2))
        return out
    if plan == "12":                                  # yeni ses (Omar): her metin baştan, yalnız onun örneğiyle
        var = hileli(say) != say
        t = TOHUMLAR[:16] if kind in ("harf", "hece") else TOHUMLAR[:6] if kind == "cumle" else TOHUMLAR[:10]
        out = []
        for n, s in enumerate(t):
            hile = "ج" in say and var and n % 2 == 0
            tempo = (1.0, 0.93, 0.86)[(n // 2) % 3]           # titreme yapmasın diye çok yavaşlatmadan
            out.append((s, 4, hile, tempo, False))
        return out
    if plan == "11":                                  # boğaz harfleri 3. tur: baskınlık denetimi (ح/ه/خ, ع/ء ayrımı)
        var = hileli(say) != say
        t = TOHUMLAR if kind in ("harf", "hece") else TOHUMLAR[:8] if kind == "cumle" else TOHUMLAR[:12]
        tek = tasiyici.uygun_mu(say)
        out = []
        for n, s in enumerate(t):
            hile = "ج" in say and var and n % 2 == 0
            tempo = ((1.0, 0.9) if kind == "cumle" else (0.9, 0.8, 1.0, 0.7))[(n // 3) % (2 if kind == "cumle" else 4)]
            out.append((s, (1, 2, 3)[n % 3], hile, tempo, tek and kind not in ("harf", "hece") and n % 3 == 2))
        return out
    if plan == "10":                                  # boğaz harfleri 2. tur: daha yavaş tempo, tek kelimede taşıyıcı
        var = hileli(say) != say
        t = TOHUMLAR if kind in ("harf", "hece") else TOHUMLAR[:8] if kind == "cumle" else TOHUMLAR[:12]
        tek = tasiyici.uygun_mu(say)
        out = []
        for n, s in enumerate(t):
            hile = "ج" in say and var and n % 2 == 0
            if kind == "cumle":
                tempo = (0.9, 0.85)[(n // 3) % 2]
            else:
                tempo = (0.8, 0.9, 0.7)[(n // 3) % 3]
            out.append((s, (1, 2, 3)[n % 3], hile, tempo, tek and n % 3 == 2))
        return out
    if plan == "9":                                   # boğaz harfleri (ه ح خ ع غ ق): üç örnek ses, değişen tempo
        var = hileli(say) != say
        t = TOHUMLAR if kind in ("harf", "hece") else TOHUMLAR[:8] if kind == "cumle" else TOHUMLAR[:12]
        out = []
        for n, s in enumerate(t):
            hile = "ج" in say and var and n % 2 == 0
            tempo = ((1.0, 0.9) if kind == "cumle" else (0.9, 1.0, 0.8))[(n // 3) % (2 if kind == "cumle" else 3)]
            out.append((s, (1, 2, 3)[n % 3], hile, tempo, False))
        return out
    if plan == "8":                                   # peltek beşinci tur: 7. planda tutan ayar (şedde + 0,6 tempo) hep
        bas = peltek_hile(say) != say
        t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:20]
        out = []
        for n, s in enumerate(t):
            ref = ((3, 1) if "ث" in say else (2, 3))[n % 2]
            if kind == "cumle":
                out.append((s, ref, False, (0.9, 0.8)[(n // 2) % 2], False))
            else:
                out.append((s, ref, 2 if bas else False, (0.6, 0.65, 0.55)[(n // 2) % 3], False))
        return out
    if plan == "7":                                   # peltek dördüncü tur: baştaki peltek harf şeddeli, çok yavaş
        bas = peltek_hile(say) != say
        t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:20]
        out = []
        for n, s in enumerate(t):
            ref = ((3, 1) if "ث" in say else (2, 3))[n % 2]
            hile = 2 if bas and n % 2 == 0 else False
            tempo = ((1.0, 0.9) if kind == "cumle" else (0.7, 0.6, 0.8))[(n // 2) % (2 if kind == "cumle" else 3)]
            out.append((s, ref, hile, tempo, False))
        return out
    if plan == "6":                                   # peltek üçüncü tur: taşıyıcısız, daha yavaş tempolar, en çok tohum
        var = hileli(say) != say
        t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:20]
        out = []
        for n, s in enumerate(t):
            ref = ((3, 1, 3) if "ث" in say else (3, 2, 2))[n % 3]
            hile = "ج" in say and var and n % 2 == 0
            tempo = ((1.0, 0.9) if kind == "cumle" else (0.8, 0.7, 0.9, 1.0))[(n // 3) % (2 if kind == "cumle" else 4)]
            out.append((s, ref, hile, tempo, False))
        return out
    if plan == "5":                                   # peltek ikinci tur: üçüncü örnek ses, taşıyıcı cümle, çok tohum
        var = hileli(say) != say
        t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:15]
        tek = tasiyici.uygun_mu(say)
        out = []
        for n, s in enumerate(t):
            if "ث" in say:
                ref = (3, 1, 3)[n % 3]                    # üçüncü örnekte iki θ var (وَثَلَاثُونَ، الْمُثِيرِ)
            else:
                ref = (3, 2, 2)[n % 3]                    # ð: ikinci (جَاذِبًا) ve üçüncü örnek (بِهَذَا)
            hile = "ج" in say and var and n % 2 == 0
            if kind == "cumle":
                tempo = (1.0, 0.9)[(n // 3) % 2]
            else:
                tempo = (0.85, 1.0, 0.75)[(n // 3) % 3]
            out.append((s, ref, hile, tempo, tek and n % 2 == 1))
        return out
    if plan == "4":                                   # peltek harfler (ث ذ ظ): bol deneme, iki örnek ses, yavaş tempo
        var = hileli(say) != say
        t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:10]
        out = []
        for n, s in enumerate(t):
            if "ج" in say:
                ref, hile = (1 if n % 3 == 2 else 2), var and n % 2 == 0
            elif "ث" in say:
                ref, hile = (1 if n % 3 != 2 else 2), False   # ilk örnekte θ var (الثِّمَارُ)
            else:
                ref, hile = (2 if n % 3 != 2 else 1), False   # ikinci örnekte ð var (جَاذِبًا)
            if kind == "cumle":
                tempo = 1.0 if n % 2 == 0 else 0.9
            else:
                tempo = (0.85, 1.0, 0.75)[n % 3]             # yavaş okuyuşta peltek ses uzar, daha net duyulur
            out.append((s, ref, hile, tempo))
        return out
    if plan != "2":
        cift = any(h in say for h in "جذ")
        t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:4]
        return [(s, 2 if (cift and n % 2 == 1) else 1, False, None) for n, s in enumerate(t)]
    var = hileli(say) != say
    t = TOHUMLAR if kind != "cumle" else TOHUMLAR[:6]
    out = []
    for n, s in enumerate(t):
        if "ج" in say:
            ref = 1 if n % 3 == 2 else 2                  # çoğunlukla ikinci örnek (ج'yi c okuyor)
            hile = var and n % 2 == 0
        elif "ذ" in say:
            ref, hile = (2 if n % 2 == 0 else 1), False
        else:
            ref, hile = (1 if n % 2 == 0 else 2), False   # ث: ilk örnekte θ var (الثِّمَارُ)
        tempo = 1.0 if (kind == "cumle" or (n // 2) % 2 == 0) else 0.85   # cümlede hız aynı kalır
        out.append((s, ref, hile, tempo))
    return out
# ikinci örnek: aynı konuşmacı (Arabic Speech Corpus, Nawar Halabi), ج ve ذ'yi fasih okuduğu bir cümle
REF2_TEXT = "أَتَاحَتْ لِلْبَائِعِ الْمُتَجَوِّلِ أَنْ يَكُونَ جَاذِبًا لِلْمُوَاطِنِ الْأَقَلِّ دَخْلًا"
# üçüncü örnek: aynı konuşmacı; iki θ (وَثَلَاثُونَ، الْمُثِيرِ) ve bir ð (بِهَذَا)
# yeni ses (Aralık 2026): Omar H. Eldahan, LibriVox "Tabai al-Istibdad" 2. bölüm (kamu malı kayıt)
REF4_TEXT = "فِي حُقُوقِ قَوْمٍ بِالْمَشِيئَةِ وَبِلَا خَوْفِ تَبِعَةٍ، وَقَدْ تَطْرَأُ مَزِيدَاتٌ"
SN_HARF_REF4 = 6.83 / 87                                 # bu örnekte harf başına süre (sn)
YENI_SES = ("12", "13", "14", "15", "16")                                       # bu planlar yalnız yeni sesle üretir
REF3_TEXT = "وَبِهَذَا يَبْقَى مِئَةٌ وَسِتَّةٌ وَثَلَاثُونَ مُحْتَجَزًا فِي الْمُعْتَقَلِ الْمُثِيرِ لِلْجَدَلْ"


def oku(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "24000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32), 24000


def yaz(wav, sr, path, tmp):
    thr = 0.02 * max(1e-6, float(np.abs(wav).max()))
    nz = np.where(np.abs(wav) > thr)[0]
    if len(nz):
        wav = wav[max(0, nz[0] - int(0.04 * sr)): nz[-1] + int(0.12 * sr)]
    rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
    wav = wav * min(0.09 / rms, 0.9 / (float(np.abs(wav).max()) + 1e-9))
    sf.write(tmp, wav, sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-ac", "1", "-c:a", "libopus", "-b:a", "40k",
                    "-application", "audio", path], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metinler", default="metinler.json")
    ap.add_argument("--mevcut", default="mevcut")
    ap.add_argument("--ref", default="ref.wav")
    ap.add_argument("--ref2", default="ref2.wav")
    ap.add_argument("--ref3", default="ref3.wav")
    ap.add_argument("--ref4", default="ref_omar.wav")
    ap.add_argument("--cikti", default="ses_out")
    ap.add_argument("--parca", default="0/1")
    ap.add_argument("--sure", type=int, default=0)
    args = ap.parse_args()
    if PLAN in YENI_SES:
        uret.SN_HARF = SN_HARF_REF4                         # kısa metinlerde en az süre, yeni sesin hızına göre
    device = "cuda" if torch.cuda.is_available() else "cpu"
    judge = uret.Judge(device)
    fon = fonem.Fonem(device)
    tts = None
    items = json.load(open(args.metinler, encoding="utf-8"))
    i, n = map(int, args.parca.split("/"))
    items = [x for j, x in enumerate(items) if j % n == i]
    os.makedirs(args.cikti, exist_ok=True)
    idx_path = os.path.join(args.cikti, f"index_{i}.json")
    den_path = os.path.join(args.cikti, f"denetim_{i}.json")
    index, den = {}, {}
    tmp = os.path.join(args.cikti, "_tmp.wav")
    t0 = time.time()
    for c, it in enumerate(items, 1):
        if args.sure and time.time() - t0 > args.sure:
            uret.report("süre doldu, burada durdu")
            break
        text, kind = it["t"], it["k"]
        plan = it.get("p") or PLAN                          # metnin kendi planı (karışık turlar için)
        k = uret.key(text)
        say = uret.okunus(text, kind)
        try:
            best = None
            eski = os.path.join(args.mevcut, k + ".ogg")
            # z: okunuşu değişti / eski ses, geçersiz. 13. planda mevcut ses yeni sesin önceki turundandır:
            # yeni denetimden geçerse yeniden üretilmez
            if os.path.exists(eski) and not it.get("z") and (plan not in YENI_SES or plan in ("13", "14")):
                w, sr = oku(eski)
                p, ok, d = denetim.puanla(say, w, sr, judge, fon, kind)
                best = (p, ok, "eski", None, sr, d, 0)
            if best is None or not best[1]:
                if tts is None:
                    import silma_tts.infer.utils_infer as U
                    U.normalize_last_word = lambda t: t.strip()
                    from silma_tts.api import SilmaTTS
                    tts = SilmaTTS(device=device)
                for n_try, dn in enumerate(denemeler(say, kind, plan), 1):
                    seed, ref, hile, tempo = dn[:4]
                    if ref == 4 and not os.path.exists(args.ref4):
                        raise FileNotFoundError("yeni sesin örneği yok")   # eski sese düşmesin
                    if (ref == 2 and not os.path.exists(args.ref2)) or (ref == 3 and not os.path.exists(args.ref3)):
                        ref = 1
                    gen = peltek_hile(say) if hile == 2 else (hileli(say) if hile else say)
                    tasi = (dn[4] if len(dn) > 4 else plan == "3") and tasiyici.uygun_mu(say)
                    if tasi:
                        gen = f"{tasiyici.TASIYICILAR[0]} {gen}"
                    ref_file, ref_text = {1: (args.ref, uret.REF_TEXT), 2: (args.ref2, REF2_TEXT),
                                          3: (args.ref3, REF3_TEXT), 4: (args.ref4, REF4_TEXT)}[ref]
                    wav, sr, _ = tts.infer(ref_file=ref_file, ref_text=ref_text, gen_text=gen, file_wave=tmp,
                                           seed=seed, nfe_step=(dn[5] if len(dn) > 5 else 16), remove_silence=False,
                                           show_info=lambda *a, **kw: None, speed=uret.hiz(gen, tempo),
                                           force_tashkeel=False)
                    wav = np.asarray(wav, dtype=np.float32)
                    if tasi:                                   # kelimeyi taşıyıcı cümleden kes
                        pay = (len(tasiyici.TASIYICILAR[0]) + 1) / (len(gen) + 2)
                        wav = tasiyici.kes(fon, wav, sr, say, pay)
                        if wav is None:
                            continue
                    p, ok, d = denetim.puanla(say, wav, sr, judge, fon, kind)
                    if tasi and (len((d.get("h2") or "").split()) > len(say.split())
                                 or tasiyici.kalinti_var(say, (d.get("f") or "").split())):
                        ok, p = False, p - 1.0                 # taşıyıcıdan kalıntı duyuluyor (ذَا ظَرْف): geçersiz
                    d.update(ref=ref, hile=int(hile), tempo=tempo or uret.TEMPO, tasi=int(bool(tasi)), nfe=(dn[5] if len(dn) > 5 else 16))
                    if best is None or p > best[0] or (ok and not best[1]):
                        best = (p, ok, "yeni", wav, sr, d, n_try)
                    if ok:
                        break
            p, ok, src, wav, sr, d, n_try = best
            den[k] = {"t": text, "v": say, "k": kind, "kaynak": src, "p": p, "ok": ok, "n": n_try, **d}
            eski_gecti = src == "eski" and ok and plan in ("13", "14")    # önceki turun sesi şimdi geçti: o da yazılır
            if src == "yeni" or eski_gecti:
                if eski_gecti:
                    shutil.copyfile(eski, os.path.join(args.cikti, k + ".ogg"))
                else:
                    yaz(wav, sr, os.path.join(args.cikti, k + ".ogg"), tmp)
                index[k] = {"t": text, "v": say, "k": kind, "ok": bool(ok), "s": p, "n": n_try, "h": d["h2"],
                            "f": d["f"], "u": d["u"], "c": d["c"], "hi": d["hi"], "ae": d.get("ae", 0), "fs": d["fs"],
                            "es": d["es"], "ref": d.get("ref"), "hile": d.get("hile", 0), "tempo": d.get("tempo"),
                            "pe": d.get("pe", 0), "net": d.get("net", 1.0), "ge": d.get("ge", 0),
                            "gnet": d.get("gnet", 1.0)}
        except Exception:
            import traceback
            traceback.print_exc()
            uret.report(f"{c}/{len(items)} hata, atlandı")
        if c % 10 == 0 or c == len(items):
            json.dump(index, open(idx_path, "w", encoding="utf-8"), ensure_ascii=False)
            json.dump(den, open(den_path, "w", encoding="utf-8"), ensure_ascii=False)
            uret.report(f"{c}/{len(items)}  {(time.time() - t0) / 60:.1f} dk  değişen: {len(index)}")
    json.dump(index, open(idx_path, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(den, open(den_path, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    main()
