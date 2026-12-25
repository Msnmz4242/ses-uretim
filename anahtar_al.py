"""GitHub Actions işinde çalışır: ses anahtarını gizli değişken (secret) olmadan, işe özel bir anahtar
değişimiyle alır.

1. İş, kendine tek kullanımlık bir X25519 anahtar çifti üretir. Özel anahtar yalnız bu işin belleğindedir.
2. Açık anahtar 'anahtar' dalına istek/<kimlik>.pub olarak yazılır (açık anahtar gizli değildir).
3. Üretimi başlatan kişi, ses anahtarını bu açık anahtara şifreleyip cevap/<kimlik>.bin olarak aynı dala yazar
   (X25519 + HKDF-SHA256 + AES-GCM). Bu dosyayı yalnız bu işin özel anahtarı açabilir.
4. Açılan ses anahtarı ~/.ses_anahtar dosyasına yazılır (calistir.py okur). Konsola yalnız durum yazılır.

Kullanım: python anahtar_al.py --kimlik <run_id>-<deneme>-<parça> [--bekle saniye]
"""
import argparse, os, subprocess, time

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

DAL = "anahtar"
REFSPEC = f"+refs/heads/{DAL}:refs/remotes/origin/{DAL}"     # checkout'un sığ deposunda da uzak dal güncellensin


def git(*a, cwd=None, check=True, text=True):
    return subprocess.run(["git", *a], cwd=cwd, check=check, capture_output=True, text=text)


def anahtar_ac(ozel, kimlik, veri):
    eph, iv, ct = veri[:32], veri[32:44], veri[44:]
    ortak = ozel.exchange(X25519PublicKey.from_public_bytes(eph))
    k = HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=b"ses-uretim/" + kimlik.encode()).derive(ortak)
    return AESGCM(k).decrypt(iv, ct, kimlik.encode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kimlik", required=True)
    ap.add_argument("--bekle", type=int, default=3600)
    a = ap.parse_args()
    ozel = X25519PrivateKey.generate()
    acik = ozel.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    git("config", "--global", "user.name", "github-actions[bot]")
    git("config", "--global", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    wt = os.path.expanduser("~/anahtar_dali")
    git("fetch", "-q", "origin", REFSPEC)
    git("worktree", "add", "-f", "--detach", wt, f"origin/{DAL}")
    os.makedirs(os.path.join(wt, "istek"), exist_ok=True)
    with open(os.path.join(wt, "istek", a.kimlik + ".pub"), "w") as f:
        f.write(acik + "\n")
    git("add", "istek", cwd=wt)
    git("commit", "-q", "-m", f"istek {a.kimlik}", cwd=wt)
    for deneme in range(20):
        r = git("push", "-q", "origin", f"HEAD:{DAL}", cwd=wt, check=False)
        if r.returncode == 0:
            break
        time.sleep(2 + deneme)
        git("fetch", "-q", "origin", REFSPEC, cwd=wt)
        git("rebase", "-q", f"origin/{DAL}", cwd=wt)
    else:
        raise SystemExit("açık anahtar yazılamadı")
    print("açık anahtar yazıldı, ses anahtarı bekleniyor", flush=True)

    t0 = time.time()
    while time.time() - t0 < a.bekle:
        git("fetch", "-q", "origin", REFSPEC, check=False)
        r = git("cat-file", "-p", f"origin/{DAL}:cevap/{a.kimlik}.bin", check=False, text=False)
        if r.returncode == 0 and len(r.stdout) > 44:
            k = anahtar_ac(ozel, a.kimlik, r.stdout)
            if len(k) != 32:
                raise SystemExit("ses anahtarı hatalı")
            yol = os.path.expanduser("~/.ses_anahtar")
            fd = os.open(yol, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(k.hex())
            print(f"ses anahtarı alındı ({round(time.time() - t0)} sn)", flush=True)
            return
        time.sleep(10)
    raise SystemExit("ses anahtarı gelmedi")


if __name__ == "__main__":
    main()
