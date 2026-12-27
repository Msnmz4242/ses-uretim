"""GitHub Actions içinde çalışır: şifreli metinleri açar, sesleri üretir, çıktıyı şifreler.

Herkese açık kayıtlarda yalnızca ilerleme sayıları görünür; her şey (metinler, kütüphane
çıktıları, hatalar) şifreli günlüğe yazılır.

Kullanım: SES_ANAHTAR=<64 hex> python calistir.py --parca 3/20 --sure 18000
Anahtar ortam değişkeninde yoksa ~/.ses_anahtar dosyasından okunur (anahtar_al.py yazar).
Girdi klasörü SES_GIRDI ile seçilir (varsayılan: girdi).
"""
import argparse, gzip, io, os, secrets, subprocess, sys, tarfile


def aes():
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    k = os.environ.get("SES_ANAHTAR", "").strip()
    dosya = os.path.expanduser("~/.ses_anahtar")
    if not k and os.path.exists(dosya):
        k = open(dosya).read().strip()
    if len(k) != 64:
        print("Ses anahtarı yok ya da hatalı (64 karakter olmalı).", flush=True)
        sys.exit(2)
    return AESGCM(bytes.fromhex(k))


def seal(a, data):
    iv = secrets.token_bytes(12)
    return iv + a.encrypt(iv, data, None)


G = os.environ.get("SES_GIRDI", "girdi")


def g(ad):
    return os.path.join(G, ad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parca", default="0/1")
    ap.add_argument("--sure", default="0")
    ap.add_argument("--girdi", default=g("metinler.enc"))
    args = ap.parse_args()
    # İngilizce Chatterbox modu: ayrı sanal ortam (sistem paketlerini görür), sonra kendini oradan yeniden başlatır
    mod0 = open(g("mod.txt")).read().strip() if os.path.exists(g("mod.txt")) else "uret"
    if mod0 == "en_cb" and not os.environ.get("CB_ORTAM"):
        venv = os.path.expanduser("~/cb")
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", venv], check=True)
        subprocess.run([os.path.join(venv, "bin", "pip"), "install", "-q", "--no-deps", "-r", "gereksinimler_cb.txt"],
                       check=True)
        os.environ["CB_ORTAM"] = "1"
        py = os.path.join(venv, "bin", "python")
        os.execv(py, [py] + sys.argv)
    a = aes()
    i = args.parca.split("/")[0]
    os.makedirs("cikti", exist_ok=True)

    # ikinci tur gibi durumlarda farklı denemeler (tohumlar.txt: "41,53,67,...")
    if os.path.exists(g("tohumlar.txt")):
        os.environ["SES_TOHUMLAR"] = open(g("tohumlar.txt")).read().strip()
    if os.path.exists(g("siki.txt")):                      # İngilizce 2. tur: her kelime birebir duyulmalı
        os.environ["SES_SIKI"] = "1"
    if os.path.exists(g("hiz.txt")):                       # konuşma hızı (1.0 = örnek ses)
        os.environ["SES_HIZ"] = open(g("hiz.txt")).read().strip()
    if os.path.exists(g("plan.txt")):                      # düzeltme turunun deneme planı (1, 2)
        os.environ["SES_PLAN"] = open(g("plan.txt")).read().strip()

    # 1) metinler
    raw = open(args.girdi, "rb").read()
    open("metinler.json", "wb").write(gzip.decompress(a.decrypt(raw[:12], raw[12:], None)))

    # 2) örnek ses: ref.wav (Arabic Speech Corpus, Nawar Halabi, CC BY 4.0) repoda duruyor
    if not os.path.exists("ref.wav"):
        print("ref.wav bulunamadı", flush=True)
        sys.exit(2)

    # 3) konsol = yalnız ilerleme; diğer her şey günlüğe
    progress = os.dup(1)
    os.environ["ILERLEME_FD"] = str(progress)
    log = open("gunluk.txt", "w")
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.stdout = os.fdopen(1, "w", buffering=1)
    sys.stderr = os.fdopen(2, "w", buffering=1)
    status = 0
    try:
        mod = open(g("mod.txt")).read().strip() if os.path.exists(g("mod.txt")) else "uret"
        if mod == "duzelt":
            # mevcut sesler (şifreli tar) → mevcut/: önce denetlenir, geçemeyenler yeniden üretilir
            raw = open(g("mevcut.enc"), "rb").read()
            with tarfile.open(fileobj=io.BytesIO(a.decrypt(raw[:12], raw[12:], None))) as t:
                t.extractall("mevcut", filter="data")
            import duzelt
            sys.argv = ["duzelt.py", "--metinler", "metinler.json", "--mevcut", "mevcut", "--ref", "ref.wav",
                        "--cikti", "ses_out", "--parca", args.parca, "--sure", args.sure]
            duzelt.main()
        elif mod == "en_cb":
            # İngilizce: Chatterbox Turbo (MIT), ses örneği ref_liam.wav (Kokoro-82M am_liam, Apache 2.0)
            import uret_en_cb
            sys.argv = ["uret_en_cb.py", "--metinler", "metinler.json", "--cikti", "ses_out",
                        "--parca", args.parca, "--sure", args.sure]
            uret_en_cb.main()
        else:
            import uret
            sys.argv = ["uret.py", "--metinler", "metinler.json", "--ref", "ref.wav", "--cikti", "ses_out",
                        "--parca", args.parca, "--sure", args.sure]
            uret.main()
    except BaseException as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        os.write(progress, f"HATA: {type(e).__name__}\n".encode())
        status = 1
    finally:
        sys.stdout.flush(); sys.stderr.flush()

    # 4) çıktıyı şifrele
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        if os.path.isdir("ses_out"):
            for name in sorted(os.listdir("ses_out")):
                if name.endswith((".ogg", ".json")):
                    t.add(os.path.join("ses_out", name), arcname=name)
    open(f"cikti/ses_{i}.enc", "wb").write(seal(a, buf.getvalue()))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        if os.path.isdir("ses_out/usta"):
            t.add("ses_out/usta", arcname="usta")
    open(f"cikti/usta_{i}.enc", "wb").write(seal(a, buf.getvalue()))
    log.flush()
    open(f"cikti/gunluk_{i}.enc", "wb").write(seal(a, gzip.compress(open("gunluk.txt", "rb").read())))
    n = len([x for x in os.listdir("ses_out") if x.endswith(".ogg")]) if os.path.isdir("ses_out") else 0
    os.write(progress, f"bitti: {n} ses\n".encode())
    sys.exit(status)


if __name__ == "__main__":
    main()
