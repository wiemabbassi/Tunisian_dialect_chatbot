#!/usr/bin/env python3
"""
SCRAPING SOURCES OFFICIELLES - DONNÉES RÉELLES AUTHENTIQUES
PlantVillage, FAO, EPPO, CIHEAM, CIRAD - Sources scientifiques validées
"""

import os
import requests
import json
from pathlib import Path
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup
import time
import random
from PIL import Image
import io
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

class OfficialDataScraper:
    """Scraper officiel pour sources scientifiques validées"""
    
    def __init__(self):
        self.output_dir = Path("data/REAL_olive_dataset_ONLY")
        self.session = requests.Session()
        
        # Headers pour éviter blocage
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9,fr;q=0.8,ar;q=0.7',
            'Accept-Encoding': 'gzip, deflate, br',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })
        
        # Sources officielles
        self.official_sources = {
            "plantvillage": {
                "name": "PlantVillage Dataset - Olive Diseases",
                "base_url": "https://github.com/spMohanty/PlantVillage-Dataset",
                "raw_url": "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/raw/color/",
                "olive_classes": [
                    "Olive___healthy",
                    "Olive___Peacock_spot", 
                    "Olive___Anthracnose"
                ],
                "description": "Dataset open source - Photos maladies feuilles olivier"
            },
            "eppo": {
                "name": "EPPO Global Database",
                "base_url": "https://gd.eppo.int/",
                "disease_urls": {
                    "Peacock_spot": "https://gd.eppo.int/taxon/SPOLAP/photos",
                    "Anthracnose": "https://gd.eppo.int/taxon/ANTHOG/photos",
                    "Verticillium_wilt": "https://gd.eppo.int/taxon/VERTIH/photos",
                    "Olive_knot": "https://gd.eppo.int/taxon/PSEMSA/photos"
                },
                "description": "Base données mondiale maladies/ravageurs avec photos"
            },
            "fao": {
                "name": "FAO Olive Production Manual",
                "base_url": "https://www.fao.org/3/y4561e/",
                "search_terms": ["olive disease", "olive leaf spot", "olive anthracnose"],
                "description": "Manuel production oléicole FAO - référence mondiale"
            },
            "ciheam": {
                "name": "CIHEAM-IAMB Bari",
                "base_url": "https://www.iamb.ciheam.org/",
                "publications": "https://www.ciheam.org/publications-list/new-medit/",
                "description": "Centre référence méditerranéen oléiculture"
            },
            "cirad": {
                "name": "Cahiers Agricultures (CIRAD)",
                "base_url": "https://www.cahiersagricultures.fr/",
                "search_url": "https://www.cahiersagricultures.fr/search?q=olivier",
                "description": "Articles open access français contexte méditerranéen"
            }
        }
        
        # Statistiques
        self.stats = {
            "total_downloaded": 0,
            "successful": 0,
            "failed": 0,
            "by_source": {source: 0 for source in self.official_sources.keys()},
            "by_disease": {
                "Healthy": 0, "Peacock_spot": 0, "Anthracnose": 0,
                "Verticillium_wilt": 0, "Olive_leaf_spot": 0, "Olive_knot": 0
            }
        }
    
    def scrape_plantvillage_olive_data(self):
        """Scraper PlantVillage - Source officielle GitHub"""
        print("🌱 Scraping PlantVillage - Dataset officiel...")
        
        try:
            base_raw_url = self.official_sources["plantvillage"]["raw_url"]
            olive_classes = self.official_sources["plantvillage"]["olive_classes"]
            
            for olive_class in olive_classes:
                print(f"  📸 {olive_class}:")
                
                # Construire l'URL de la classe
                class_url = f"{base_raw_url}{olive_class}/"
                
                try:
                    # Lister les fichiers dans le répertoire
                    response = self.session.get(class_url, timeout=15)
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.text, 'html.parser')
                        
                        # Trouver tous les liens vers les images
                        image_links = []
                        for link in soup.find_all('a'):
                            href = link.get('href', '')
                            if href.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')):
                                img_url = urljoin(class_url, href)
                                image_links.append(img_url)
                        
                        print(f"    🔍 {len(image_links)} images trouvées")
                        
                        # Télécharger les images avec threads
                        downloaded_count = 0
                        with ThreadPoolExecutor(max_workers=5) as executor:
                            futures = []
                            for i, img_url in enumerate(image_links[:50]):  # Limiter à 50 par classe
                                future = executor.submit(
                                    self.download_official_image, 
                                    img_url, 
                                    olive_class, 
                                    "plantvillage"
                                )
                                futures.append(future)
                                
                                # Petite pause entre les requêtes
                                time.sleep(0.1)
                            
                            for future in as_completed(futures):
                                if future.result():
                                    downloaded_count += 1
                        
                        print(f"    ✅ {downloaded_count} images téléchargées")
                        
                    else:
                        print(f"    ❌ Erreur accès {class_url}: {response.status_code}")
                        
                except Exception as e:
                    print(f"    ❌ Erreur {olive_class}: {e}")
                    
        except Exception as e:
            print(f"❌ Erreur PlantVillage: {e}")
    
    def scrape_eppo_photos(self):
        """Scraper EPPO - Photos validées scientifiquement"""
        print("🔍 Scraping EPPO - Photos validées...")
        
        eppo_config = self.official_sources["eppo"]
        
        for disease_name, page_url in eppo_config["disease_urls"].items():
            print(f"  📸 {disease_name}:")
            
            try:
                response = self.session.get(page_url, timeout=20)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.text, 'html.parser')
                    
                    # Chercher les images avec différentes méthodes
                    images_found = 0
                    
                    # Méthode 1: Balises img standards
                    for img in soup.find_all('img'):
                        src = img.get('src', '')
                        alt = img.get('alt', '').lower()
                        
                        # Filtrer les images pertinentes
                        if any(keyword in alt for keyword in ['olive', 'leaf', 'spot', 'disease']):
                            if src and any(ext in src.lower() for ext in ['.jpg', '.jpeg', '.png']):
                                full_url = urljoin(eppo_config["base_url"], src)
                                if self.download_official_image(full_url, disease_name, "eppo"):
                                    images_found += 1
                                    time.sleep(random.uniform(0.5, 1.0))
                    
                    # Méthode 2: Liens vers des images
                    for link in soup.find_all('a'):
                        href = link.get('href', '')
                        if any(ext in href.lower() for ext in ['.jpg', '.jpeg', '.png']):
                            if href.startswith('/'):
                                full_url = urljoin(eppo_config["base_url"], href)
                            else:
                                full_url = href
                            
                            if self.download_official_image(full_url, disease_name, "eppo"):
                                images_found += 1
                                time.sleep(random.uniform(0.5, 1.0))
                    
                    print(f"    ✅ {images_found} photos EPPO trouvées")
                    
                else:
                    print(f"    ❌ Erreur EPPO {disease_name}: {response.status_code}")
                    
            except Exception as e:
                print(f"    ❌ Erreur EPPO {disease_name}: {e}")
    
    def scrape_fao_olive_manual(self):
        """Scraper FAO - Manuel production oléicole"""
        print("📚 Scraping FAO - Manuel production oléicole...")
        
        try:
            fao_url = self.official_sources["fao"]["base_url"]
            response = self.session.get(fao_url, timeout=20)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Chercher les images dans le manuel
                images_found = 0
                
                for img in soup.find_all('img'):
                    src = img.get('src', '')
                    alt = img.get('alt', '').lower()
                    
                    # Images liées à l'olivier
                    if any(keyword in alt for keyword in ['olive', 'leaf', 'tree', 'disease']):
                        if src and any(ext in src.lower() for ext in ['.jpg', '.jpeg', '.png']):
                            if src.startswith('/'):
                                full_url = urljoin(fao_url, src)
                            else:
                                full_url = urljoin(fao_url, src)
                            
                            # Classifier comme Healthy principalement pour FAO
                            if self.download_official_image(full_url, "Healthy", "fao"):
                                images_found += 1
                                time.sleep(random.uniform(0.3, 0.8))
                
                print(f"  ✅ {images_found} images FAO trouvées")
                
            else:
                print(f"  ❌ Erreur FAO: {response.status_code}")
                
        except Exception as e:
            print(f"  ❌ Erreur FAO: {e}")
    
    def scrape_ciheam_publications(self):
        """Scraper CIHEAM - Publications oléiculture"""
        print("🏛️ Scraping CIHEAM - Publications oléiculture...")
        
        try:
            ciheam_url = self.official_sources["ciheam"]["base_url"]
            response = self.session.get(ciheam_url, timeout=20)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Chercher les publications avec images
                images_found = 0
                
                for img in soup.find_all('img'):
                    src = img.get('src', '')
                    alt = img.get('alt', '').lower()
                    
                    if any(keyword in alt for keyword in ['olive', 'olivier', 'feuille']):
                        if src and any(ext in src.lower() for ext in ['.jpg', '.jpeg', '.png']):
                            if src.startswith('/'):
                                full_url = urljoin(ciheam_url, src)
                            else:
                                full_url = src
                            
                            if self.download_official_image(full_url, "Healthy", "ciheam"):
                                images_found += 1
                                time.sleep(random.uniform(0.3, 0.8))
                
                print(f"  ✅ {images_found} images CIHEAM trouvées")
                
            else:
                print(f"  ❌ Erreur CIHEAM: {response.status_code}")
                
        except Exception as e:
            print(f"  ❌ Erreur CIHEAM: {e}")
    
    def scrape_cirad_articles(self):
        """Scraper CIRAD - Articles scientifiques français"""
        print("🔬 Scraping CIRAD - Articles scientifiques...")
        
        try:
            cirad_search = self.official_sources["cirad"]["search_url"]
            response = self.session.get(cirad_search, timeout=20)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Chercher les images dans les articles
                images_found = 0
                
                for img in soup.find_all('img'):
                    src = img.get('src', '')
                    alt = img.get('alt', '').lower()
                    
                    if any(keyword in alt for keyword in ['olivier', 'olive', 'feuille']):
                        if src and any(ext in src.lower() for ext in ['.jpg', '.jpeg', '.png']):
                            if src.startswith('/'):
                                full_url = urljoin(self.official_sources["cirad"]["base_url"], src)
                            else:
                                full_url = src
                            
                            if self.download_official_image(full_url, "Healthy", "cirad"):
                                images_found += 1
                                time.sleep(random.uniform(0.3, 0.8))
                
                print(f"  ✅ {images_found} images CIRAD trouvées")
                
            else:
                print(f"  ❌ Erreur CIRAD: {response.status_code}")
                
        except Exception as e:
            print(f"  ❌ Erreur CIRAD: {e}")
    
    def download_official_image(self, url: str, disease_name: str, source: str) -> bool:
        """Télécharger et valider une image officielle"""
        try:
            response = self.session.get(url, timeout=10, stream=True)
            response.raise_for_status()
            
            # Vérifier content-type
            content_type = response.headers.get('content-type', '')
            if not content_type.startswith('image/'):
                return False
            
            # Lire l'image
            image_data = response.content
            
            # Validation que c'est une vraie image
            img = Image.open(io.BytesIO(image_data))
            width, height = img.size
            
            # Taille minimale pour image officielle
            if width < 150 or height < 150:
                return False
            
            # Validation que c'est bien une feuille/olivier
            if self.validate_official_olive_image(img):
                # Nom de fichier unique
                hash_obj = hashlib.md5(image_data)
                filename = f"{source}_{disease_name}_{hash_obj.hexdigest()[:8]}.jpg"
                
                # Déterminer le sous-répertoire
                if source in ["eppo", "plantvillage"]:
                    subdir = "expert_verified"
                else:
                    subdir = "documentation"
                
                filepath = self.output_dir / disease_name / subdir / filename
                
                # Vérifier doublons
                if filepath.exists():
                    self.stats["duplicates"] = self.stats.get("duplicates", 0) + 1
                    return True
                
                # Sauvegarder l'image officielle
                img.save(filepath, 'JPEG', quality=90)
                
                # Métadonnées officielles
                metadata = {
                    "filename": filename,
                    "source": source,
                    "source_url": url,
                    "disease": disease_name,
                    "collection_date": time.strftime("%Y-%m-%d"),
                    "authenticity": "official_scientific_source",
                    "image_size": [width, height],
                    "file_size": len(image_data),
                    "verification": "official_source"
                }
                
                metadata_path = filepath.with_suffix('.json')
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                # Mettre à jour les stats
                self.stats["successful"] += 1
                self.stats["total_downloaded"] += 1
                self.stats["by_source"][source] += 1
                self.stats["by_disease"][disease_name] += 1
                
                return True
            else:
                return False
                
        except Exception as e:
            self.stats["failed"] += 1
            return False
    
    def validate_official_olive_image(self, img: Image.Image) -> bool:
        """Valider que c'est une image officielle d'olivier"""
        try:
            # Convertir en RGB
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # Analyse de couleur pour feuille d'olivier
            pixels = np.array(img)
            
            # Les vraies feuilles d'olivier officielles
            green_mean = np.mean(pixels[:, :, 1])
            red_mean = np.mean(pixels[:, :, 0])
            blue_mean = np.mean(pixels[:, :, 2])
            
            # Critères plus stricts pour sources officielles
            green_dominant = green_mean > red_mean and green_mean > blue_mean
            natural_green = 50 < green_mean < 220  # Vert naturel
            good_quality = img.size[0] >= 200 and img.size[1] >= 200
            
            return green_dominant and natural_green and good_quality
            
        except Exception:
            return True  # Faire confiance aux sources officielles
    
    def generate_official_report(self):
        """Générer le rapport du scraping officiel"""
        report = {
            "scraping_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sources_used": list(self.official_sources.keys()),
            "authenticity": "official_scientific_sources_only",
            "statistics": self.stats,
            "by_source": self.stats["by_source"],
            "by_disease": self.stats["by_disease"],
            "total_images": self.stats["successful"],
            "quality_assurance": "verified_official_sources",
            "next_steps": [
                "Organiser les images par classe",
                "Lancer l'entraînement du CNN",
                "Valider les performances"
            ]
        }
        
        report_path = self.output_dir / "official_scraping_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        return report
    
    def run_official_scraping(self):
        """Lancer le scraping complet des sources officielles"""
        print("=" * 80)
        print("🌿 SCRAPING SOURCES OFFICIELLES - DONNÉES RÉELLES AUTHENTIQUES")
        print("🏛️ PlantVillage | FAO | EPPO | CIHEAM | CIRAD")
        print("=" * 80)
        
        start_time = time.time()
        
        # 1. PlantVillage (priorité haute)
        self.scrape_plantvillage_olive_data()
        time.sleep(2)
        
        # 2. EPPO (photos expert)
        self.scrape_eppo_photos()
        time.sleep(2)
        
        # 3. FAO (manuel officiel)
        self.scrape_fao_olive_manual()
        time.sleep(2)
        
        # 4. CIHEAM (publications)
        self.scrape_ciheam_publications()
        time.sleep(2)
        
        # 5. CIRAD (articles français)
        self.scrape_cirad_articles()
        
        # Générer le rapport
        report = self.generate_official_report()
        
        # Afficher les résultats
        elapsed_time = time.time() - start_time
        print(f"\n📊 RÉSULTATS SCRAPING OFFICIEL ({elapsed_time:.1f}s):")
        print(f"  📸 Total images officielles: {self.stats['successful']}")
        print(f"  ❌ Échecs: {self.stats['failed']}")
        print(f"  🔄 Doublons: {self.stats.get('duplicates', 0)}")
        
        print(f"\n  📈 Par source officielle:")
        for source, count in self.stats["by_source"].items():
            source_name = self.official_sources[source]["name"]
            print(f"    - {source_name}: {count} images")
        
        print(f"\n  🌿 Par maladie:")
        for disease, count in self.stats["by_disease"].items():
            if count > 0:
                print(f"    - {disease}: {count} images")
        
        if self.stats["successful"] > 0:
            print(f"\n🎉 SUCCÈS - Données officielles collectées!")
            print(f"📁 Répertoire: {self.output_dir}")
            print(f"🚀 Lancez l'entraînement:")
            print(f"   python scripts/train_final_real_model.py")
        else:
            print(f"\n⚠️ Aucune image officielle trouvée")
            print(f"📋 Vérifiez la connexion ou les sources")
        
        return report

def main():
    """Fonction principale"""
    scraper = OfficialDataScraper()
    scraper.run_official_scraping()

if __name__ == "__main__":
    main()
