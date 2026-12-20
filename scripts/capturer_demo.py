"""Capture l’interface réelle pour le rapport et la vidéo de démonstration."""
import asyncio
import io
import time
from pathlib import Path
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright

RACINE = Path(__file__).resolve().parents[1]
SORTIE = RACINE / "results/figures"
VIDEO = RACINE / "demo/demonstration.mp4"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


async def main():
    images = []
    actif = True
    async with async_playwright() as p:
        navigateur = await p.chromium.launch(executable_path=CHROME, headless=True)
        page = await navigateur.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1)

        async def enregistrer():
            while actif:
                debut = time.monotonic()
                try:
                    images.append(await page.screenshot(type="jpeg", quality=82, timeout=3000))
                except Exception:
                    pass
                await asyncio.sleep(max(0, .5 - (time.monotonic() - debut)))

        capture = asyncio.create_task(enregistrer())
        try:
            await page.goto("http://127.0.0.1:8501", wait_until="domcontentloaded")
            await page.get_by_text("1. Charger les données", exact=True).wait_for(timeout=30000)
            await page.wait_for_timeout(4500)
            await page.screenshot(path=str(SORTIE / "application_chargement.png"))
            await page.get_by_text("Entraîner le modèle choisi", exact=True).click()
            await page.get_by_role("button", name="Entraîner", exact=True).click()
            await page.get_by_text("Modèle actif", exact=False).wait_for(timeout=30000)
            await page.get_by_text("Matrice de confusion", exact=True).scroll_into_view_if_needed()
            await page.wait_for_timeout(4500)
            await page.screenshot(path=str(SORTIE / "application_evaluation.png"))
            # Recharger le modèle sauvegardé pour les exemples du rapport.
            await page.get_by_text("Charger le modèle retenu", exact=True).click()
            await page.get_by_role("button", name="Charger", exact=True).click()
            await page.get_by_text("Modèle actif", exact=False).wait_for(timeout=30000)
            for choix, texte, fichier in [
                ("Prédiction positive", "POSITIF — probabilité", "application_positive.png"),
                ("Prédiction négative", "NÉGATIF — probabilité", "application_negative.png"),
            ]:
                await page.wait_for_timeout(1200)
                bouton = "Exemple positif" if choix == "Prédiction positive" else "Exemple négatif"
                await page.get_by_role("button", name=bouton, exact=True).click()
                await page.wait_for_timeout(1500)
                await page.get_by_role("button", name="Prédire", exact=True).click()
                await page.get_by_text(texte, exact=False).last.wait_for(timeout=30000)
                await page.get_by_text(texte, exact=False).last.scroll_into_view_if_needed()
                await page.wait_for_timeout(4500)
                await page.screenshot(path=str(SORTIE / fichier))
        finally:
            actif = False
            await capture
            await navigateur.close()
    if not images:
        raise RuntimeError("Aucune image enregistrée.")
    VIDEO.parent.mkdir(exist_ok=True, parents=True)
    ecrivain = imageio_ffmpeg.write_frames(str(VIDEO), (1280, 720), fps=2,
                                         codec="libx264", pix_fmt_out="yuv420p",
                                         output_params=["-movflags", "+faststart"])
    ecrivain.send(None)
    for image in images:
        ecrivain.send(Image.open(io.BytesIO(image)).convert("RGB").tobytes())
    ecrivain.close()
    print(f"Vidéo : {len(images)/2:.1f} secondes")


if __name__ == "__main__":
    asyncio.run(main())
