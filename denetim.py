"""Sıkı söyleniş denetimi (kısa sesler: kelime, hece, harf adı, seçenek).

İki bağımsız kulak:
  1) harekeli Arapça tanıma (uret.Judge) — ses iki kez art arda verilir, kısa kelimede çok daha iyi duyuyor;
     yalnız ÇELİŞKİ sayılır: harekesini yazmadığı harf bilgi vermez, yazdığı hareke hedefle çelişiyorsa hata.
  2) fonem tanıma (fonem.Fonem) — ج/ث/ذ/ض harflerinin standart (fasih) okunuşu, sona eklenen ünlü ve
     kelime içinde sükûnlu iki ünsüzün arasına giren ünlü (صَرْف → saraf).
  Ünsüzler: her ünsüzü en az bir kulak duymalı (طَاءْ 'fa', ضَ 'ba', ظَ 'va' gibi yanlış harfler).
"""
import collections
import difflib
import re

import numpy as np

import fonem

HAREKE = {"َ": "a", "ً": "a", "ِ": "i", "ٍ": "i", "ُ": "u", "ٌ": "u", "ْ": "0"}
LETTER = "ء-ي"
MARK = "ً-ْٰ"


def _harf(ch):
    if ch in "أإآءؤئ":
        return "ء"
    return {"ة": "ه", "ى": "ا"}.get(ch, ch)


def iskelet(s):
    """[(harf, ünlü)] — ünlü: a/i/u, '0' (sükûn) ya da '' (yazılmamış)."""
    out = []
    for ch, mk in re.findall(f"([{LETTER}])([{MARK}]*)", s.replace("‌", "")):
        m = mk.replace("ّ", "")
        out.append((_harf(ch), HAREKE.get(m[-1:], "") if m else ""))
    return out


def celiski(hedef, duyulan):
    """Harekeli tanımanın hedefle çeliştiği yer sayısı (son harf hariç: tanıma oraya i'rab eklemeye meyilli)."""
    t, h = iskelet(hedef), iskelet(duyulan)
    if not t or not h:
        return 0
    sm = difflib.SequenceMatcher(None, [x[0] for x in t], [x[0] for x in h], autojunk=False)
    n = 0
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            i, j = a + k, b + k
            if i == len(t) - 1:
                continue
            tv, hv = t[i][1], h[j][1]
            uzun = t[i][0] in "اوي" and tv == ""          # uzun ünlü harfi / harekesiz harf: bilgi yok
            if uzun or not hv:
                continue
            if tv in ("a", "i", "u") and hv in ("a", "i", "u") and tv != hv:
                n += 1                                     # yanlış ünlü
            elif tv in ("0", "") and hv in ("a", "i", "u"):
                n += 1                                     # araya ünlü girmiş (مَوْز → مَوَز)
            elif tv in ("a", "i", "u") and hv == "0":
                n += 1                                     # ünlü yutulmuş
    return n


def harekeler_onay(hedef, duyulan):
    """Harekeli tanıma hedefteki her kısa ünlüyü (son harf hariç) aynen duyduysa True. Fonem tanıma ünlüyü
    e / ɛ / ə duyduğunda (Omar'ın sesinde fetha [æ], hızlı okuyuşta zayıf ünlü) gevşek ölçü ancak böyle kullanılır."""
    t, h = iskelet(hedef), iskelet(duyulan)
    if not t or not h:
        return False
    sm = difflib.SequenceMatcher(None, [x[0] for x in t], [x[0] for x in h], autojunk=False)
    gor = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            gor.setdefault(a + k, h[b + k][1])
    kisa = [i for i, (ch, v) in enumerate(t) if v in ("a", "i", "u") and i < len(t) - 1]
    return bool(kisa) and all(gor.get(i) == t[i][1] for i in kisa)


def harf_ihlali(hedef, ph):
    """Fasih okunuştan sapma: ج 'c' (dʒ), ث 'θ', ذ 'ð', ض 'd' olmalı."""
    p = {re.sub("[0-9ːˤ]", "", x) for x in ph}
    n = 0
    if "ج" in hedef and not p & {"dʒ", "d͡ʒ", "ɟ"} and p & {"ʒ", "z", "g", "ɡ", "j"}:
        n += 1
    if "ض" in hedef and "ð" in p and "ذ" not in hedef and "ظ" not in hedef and "d" not in p:
        n += 1
    return n


PELTEK_ESIK = 0.5          # fonem kulağının θ / ð için en az bu kadar emin olması gerekir


def peltek(hedef, tepe, duyulan=None):
    """Peltek harfler (ث → θ, ذ ظ → ð): hedefte kaç tane varsa o kadar NET duyulmalı.
    (eksik sayısı, netlik 0..1). duyulan verilirse (kısa seslerde) harekeli tanıma da aynı harfi yazmalı:
    'ثَلْج' 'falc' gibi, 'ثَقِيل' 'vakil' gibi okunursa düşer."""
    th = hedef.count("ث")
    dh = hedef.count("ذ") + hedef.count("ظ")
    if not th and not dh:
        return 0, 1.0
    net_th = sorted((p for p in tepe.get("θ", []) if p >= PELTEK_ESIK), reverse=True)
    net_dh = sorted((p for p in tepe.get("ð", []) if p >= PELTEK_ESIK), reverse=True)
    eksik = max(0, th - len(net_th)) + max(0, dh - len(net_dh))
    if duyulan is not None:
        eksik += max(0, th - duyulan.count("ث")) + max(0, dh - duyulan.count("ذ") - duyulan.count("ظ"))
    tepeler = net_th[:th] + net_dh[:dh]
    netlik = sum(tepeler) / (th + dh)
    return eksik, round(netlik, 3)


# boğaz harfleri: fonem kulağında en az bu olasılıkla duyulmalı (insan kaydında ħ / ʕ ≈ 0,4; h, q, x ≈ 0,8)
GIRTLAK_ESIK = {"ه": 0.3, "ح": 0.25, "خ": 0.3, "ع": 0.25, "غ": 0.2, "ق": 0.3}


def girtlak_beklenen(hedef):
    """Söylenmesi gereken boğaz harfleri (ه ح خ ع غ ق) sayısı; vakıfta en sondaki harekesiz ه ve ع sayılmaz."""
    say = collections.Counter()
    words = re.sub(f"[^{LETTER}{MARK} ]", " ", hedef.replace("\u200c", "")).split()
    for wi, w in enumerate(words):
        us = re.findall(f"([{LETTER}])([{MARK}]*)", w)
        for n, (ch, mk) in enumerate(us):
            if ch not in GIRTLAK_ESIK:
                continue
            if ch in "هع" and wi == len(words) - 1 and n == len(us) - 1 and not re.search("[ًٌٍَُِ]", mk):
                continue
            say[ch] += 1
    return say


HECE_FONEM = {"s.": "ʃ", "ts.": "ʒ", "ʂ": "ʃ", "ɕ": "ʃ", "tɕ": "ʒ", "tʃ": "ʒ", "ʁ": "ɣ", "χ": "x"}


def hece_fazla(hedef, ph):
    """Hece / harf adı seslerinde hedefte olmayan bir ünsüz duyuldu mu (طَ yerine 'ba', حِ sonrası 'd')? Tenvin n'si,
    w / j kaymaları ve h sayılmaz. Fazla ünsüz sayısı."""
    hedefte = set(fonem.hedef_unsuz(hedef))
    serbest = {"w", "j", "h"} | ({"n"} if re.search("[ًٌٍ]", hedef) else set())
    fazla = 0
    for p in ph:
        b = re.sub("[ːˤ0-9]", "", p)
        c = HECE_FONEM.get(b) or fonem.FONEM_SINIF.get(b) or fonem.FONEM_SINIF.get(b.rstrip("."), "")
        if c and c not in hedefte and c not in serbest:
            fazla += 1
    return fazla


def girtlak(hedef, tepe, duyulan=None):
    """İki kulakla boğaz harfi sayımı: fonem kulağında eşiği geçen bölüm sayısı ve (kısa metinlerde) harekeli
    tanımadaki harf sayısı beklenenden az olmamalı. (eksik, ortalama tepe)"""
    bek = girtlak_beklenen(hedef)
    if not bek:
        return 0, 1.0
    eksik, tepeler = 0, []
    for ch, n in bek.items():
        net = sorted((p for p in tepe.get(ch, []) if p >= GIRTLAK_ESIK[ch]), reverse=True)
        eksik += max(0, n - len(net))
        if duyulan is not None:
            eksik += max(0, n - duyulan.count(ch))
        tepeler += net[:n] + [0.0] * max(0, n - len(net))
    return eksik, round(sum(tepeler) / len(tepeler), 3)


GIRTLAK = set("عءأإؤئهة")
UNLU = fonem.A | fonem.I | fonem.U              # "ə" sayılmaz: sükûnda hafif çözülme (kalkale gibi) hata değil


def _taban(p):
    return re.sub("[ːˤ0-9]", "", p)


def araya_unlu(hedef, ph):
    """Kelime içinde sükûnlu ünsüzle sonraki ünsüz arasına giren ünlü sayısı (صَرْف → saraf, مَوْز → mawaz)."""
    t = re.sub(f"[^{fonem.LETTER}{fonem.MARK} ]", " ", hedef.replace("‌", ""))
    tu = []                                         # (sınıf, sükûn mu, harf, kelime no)
    for wi, w in enumerate(t.split()):
        us = fonem._units(w)
        for n, (ch, mk) in enumerate(us):
            prev = us[n - 1][1] if n else ""
            atla = (ch in "اآإأءئؤى" or (ch == "و" and not mk and "ُ" in prev) or (ch == "ي" and not mk and "ِ" in prev)
                    or (ch == "ل" and n == 1 and us[0][0] == "ا" and not mk))
            c = "" if atla else fonem.HARF_SINIF.get(ch, "")
            if not c:
                if tu and tu[-1][3] == wi:
                    tu[-1] = (tu[-1][0], False, tu[-1][2], wi)      # arada atlanan harf (hemze vb.): komşu değiller
                continue
            tu.append((c, "ْ" in mk, ch, wi))
    hs = []                                         # (sınıf, fonem sırası)
    son_unlu = -1
    for i, p in enumerate(ph):
        b = _taban(p)
        if b[:1] in UNLU or b == "ə":
            son_unlu = i
            continue
        c = fonem.FONEM_SINIF.get(b, "")
        if not c:
            continue
        if hs and hs[-1][0] == c and son_unlu < hs[-1][1]:
            continue                                # aynı ünsüz art arda (şedde/ikizleşme)
        hs.append((c, i))
    sm = difflib.SequenceMatcher(None, [x[0] for x in tu], [x[0] for x in hs], autojunk=False)
    eş = {}
    for a, b, size in sm.get_matching_blocks():
        for k in range(size):
            eş[a + k] = b + k
    n = 0
    for i in range(len(tu) - 1):
        c1, suk, h1, w1 = tu[i]
        h2, w2 = tu[i + 1][2], tu[i + 1][3]
        if not suk or w1 != w2 or i not in eş or (i + 1) not in eş or eş[i + 1] != eş[i] + 1:
            continue
        if h1 in GIRTLAK or h2 in GIRTLAK:
            continue
        arada = [_taban(p) for p in ph[hs[eş[i]][1] + 1: hs[eş[i + 1]][1]]]
        arada = [b for b in arada if b[:1] in UNLU]
        if h1 == "و":
            arada = [b for b in arada if b[:1] not in fonem.U]
        if h1 == "ي":
            arada = [b for b in arada if b[:1] not in fonem.I]
        if arada:
            n += 1
    return n


ZAYIF = set("wjh")                      # و ي ه: ünlü gibi duyulabilir / sonda düşer — sayılmaz
EK_FONEM = {"ɕ": "ʃ", "ʂ": "ʃ", "tɕ": "ʒ", "tʃ": "ʒ", "ʁ": "ɣ", "χ": "x"}


def iskelet_unsuz(s):
    out = []
    for ch, mk in re.findall(f"([{fonem.LETTER}])([{fonem.MARK}]*)", (s or "").replace("‌", "")):
        if ch in "اآإأءئؤىة":
            continue
        c = fonem.HARF_SINIF.get(ch, "")
        if c and c not in ZAYIF and not (out and out[-1] == c):
            out.append(c)
    return out


def fonem_unsuz(ph):
    out = []
    for p in ph:
        b = re.sub("[ːˤ0-9.]", "", p)
        c = EK_FONEM.get(b) or fonem.FONEM_SINIF.get(b, "")
        if c and c not in ZAYIF and not (out and out[-1] == c):
            out.append(c)
    return out


def _eslesen(t, h):
    sm = difflib.SequenceMatcher(None, t, h, autojunk=False)
    return {a + k for a, b, size in sm.get_matching_blocks() for k in range(size)}


def unsuz_onay(hedef, duyulan_metin, ph):
    """Hedefteki ünsüzlerin kaçta kaçını en az bir kulak (harekeli tanıma ya da fonem) duydu (0..1)."""
    t = iskelet_unsuz(hedef)
    if not t:
        return 1.0
    ok = _eslesen(t, iskelet_unsuz(duyulan_metin)) | _eslesen(t, fonem_unsuz(ph))
    return round(len(ok) / len(t), 3)


SON_A = fonem.A
SON_I = {"i", "ɪ", "y", "ɨ"}
SON_U = fonem.U


def son_unlu_hedef(hedef):
    """Son harfin açıkça yazılmış kısa ünlüsü ('a' / 'i' / 'u'); tenvin, sükûn ya da harekesiz son: None."""
    us = re.findall(f"([{LETTER}])([{MARK}]*)", hedef.replace("\u200c", "").strip().rstrip("،؟!.,:؛?"))
    if not us:
        return None
    mk = us[-1][1]
    for m, v in (("\u064e", "a"), ("\u0650", "i"), ("\u064f", "u")):
        if m in mk:
            return v
    return None


def son_unlu_celiskisi(hedef, ph):
    """Yazılı son ünlü (أَنْتَ / أَنْتِ, كِتَابُكَ / كِتَابُكِ) başka bir ünlü olarak duyulduysa 1."""
    v = son_unlu_hedef(hedef)
    if not v or not ph:
        return 0
    for p in reversed(ph):
        b = re.sub("[ːˤ0-9.]", "", p)
        if not b:
            continue
        if b in ("e", "ɛ", "ə"):
            return 0                                          # belirsiz ünlü: karar verme
        sinif = "a" if b[:1] in SON_A else "i" if b in SON_I or b[:1] in "iɪ" else "u" if b[:1] in SON_U else None
        if sinif is None:
            return 0                                          # ünsüzle bitiyor: eksik_son ayrıca sayılır
        return int(sinif != v)
    return 0


SESLI_BAS = re.compile(r"^[aeiouəɐæɑɛɪʊʌɔ]")
ZAYIF_BAS = set("وهحثذيعخغ")          # fonem tanıma bu harflerle başlayan kelimede ilk ünsüzü sık kaçırır


def bas_fazla(hedef, duyulan, ph):
    """Başa fazladan ünlü / hece eklenmiş mi (مَفْتُوح → 'a-meftuh', 'el-meftuh'). 1: evet, 0: hayır.
    Fonem tanıma sesin başında hedefte olmayan bir ünlü duyuyorsa ya da harekeli tanıma hedefin ilk iki harfinden
    önce fazladan ا / ء / ل duyuyorsa. İlk harfi zayıf ünsüz olan kelimede yalnız harekeli tanımaya bakılır."""
    harfler = re.sub("[^ء-ي]", "", hedef)
    if not harfler or harfler[0] in "اأإآءعى" or harfler.startswith("ال"):
        return 0
    if len(harfler) == 1:                      # tek harf (بْ, بّ): yardımcı ünlü doğaldır
        return 0
    fon = bool(ph) and bool(SESLI_BAS.match(_taban(ph[0])))
    t = [x[0] for x in iskelet(hedef)]
    h = [x[0] for x in iskelet(duyulan)]
    jud = False
    for off in (1, 2):
        if len(h) >= off + 2 and h[off:off + 2] == t[:2] and all(c in "اءل" for c in h[:off]):
            jud = True
    if harfler[0] in ZAYIF_BAS:
        return 1 if jud else 0
    return 1 if (fon or jud) else 0


def iki_kez(wav, sr):
    pad = np.zeros(int(0.6 * sr), np.float32)
    w = np.asarray(wav, dtype=np.float32)
    return np.concatenate([pad, w, pad, w, pad])


def puanla(hedef, wav, sr, judge, fon, kind="kelime"):
    """(puan, geçti_mi, ayrıntı)"""
    import uret
    if not uret.kisa_mi(hedef, kind) and kind == "cumle":
        ph, tepe = fon.duy_ayrintili(wav, sr)
        heard = judge.hear(wav, sr)
        s, ok, f = uret.puan(hedef, kind, heard, ph, wav, sr)
        if not ok and f.get("ok_unlusuz") and fonem.tutarli_eksik(hedef, ph) and harekeler_onay(hedef, heard):
            ok = True          # fonem tanıma kısa ünlüleri yuttu ama yanlış ünlü duymadı; harekeli tanıma hepsini aynen duydu
        hi = 1 if ("ج" in hedef and "ʒ" in {re.sub("[0-9ːˤ]", "", x) for x in ph}) else 0
        hi += harf_ihlali(hedef.replace("ج", ""), ph)
        pe, net = peltek(hedef, tepe)
        ge, gnet = girtlak(hedef, tepe)
        hi += pe + ge
        bf = bas_fazla(hedef, heard, ph)
        return round(s - 0.3 * hi - 0.5 * bf + 0.2 * net + 0.2 * gnet, 3), bool(ok and hi == 0 and bf == 0), {
            "h2": heard, "c": 0, "hi": hi, "ae": 0, "f": f["fonem"], "u": f["usim"], "fs": f["fazla_son"],
            "es": f["eksik_son"], "pe": pe, "net": net, "ge": ge, "gnet": gnet, "bf": bf}
    ph, tepe = fon.duy_ayrintili(wav, sr)
    f = fonem.olc(hedef, ph)
    duyulan = judge.hear(iki_kez(wav, sr), sr)
    c = celiski(hedef, duyulan)
    pe, net = peltek(hedef, tepe, duyulan)
    ge, gnet = girtlak(hedef, tepe, duyulan)
    hi = harf_ihlali(hedef, ph) + pe + ge
    ae = araya_unlu(hedef, ph)
    uo = unsuz_onay(hedef, duyulan, ph)
    c += son_unlu_celiskisi(hedef, ph)                       # أَنْتِ 'anta' duyulduysa
    if kind in ("hece", "harf"):
        c += hece_fazla(hedef, ph)                           # elifbada fazladan ünsüz duyulmasın
    yazili_son = son_unlu_hedef(hedef) is not None
    bos = (not ph) or fonem.duz_mu(wav)
    us = f["usim"]
    if c == 0 and f.get("usim_g", 0) > us and harekeler_onay(hedef, duyulan):
        us = f["usim_g"]                                     # ünlü [æ] / zayıf söylenmiş, tanıma harekeyi aynen duymuş
    bf = 0 if kind in ("hece", "harf") else bas_fazla(hedef, duyulan, ph)
    gecti = (not bos and c == 0 and hi == 0 and ae == 0 and uo >= 0.6 and not f["fazla_son"]
             and us >= 0.6 and not (yazili_son and f["eksik_son"]) and bf == 0)
    puan = 0.0 if bos else (1.0 - 0.3 * c - 0.3 * hi - 0.3 * ae - 0.4 * (1 - uo) - 0.3 * f["fazla_son"]
                            - 0.15 * f["eksik_son"] - 0.5 * bf + 0.2 * us + 0.2 * net + 0.2 * gnet)
    return round(puan, 3), gecti, {"h2": duyulan, "c": c, "hi": hi, "ae": ae, "uo": uo, "f": f["fonem"],
                                   "u": us, "fs": f["fazla_son"], "es": f["eksik_son"], "pe": pe, "net": net,
                                   "ge": ge, "gnet": gnet, "bf": bf}
