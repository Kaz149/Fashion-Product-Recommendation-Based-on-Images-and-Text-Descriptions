"""Regression checks for the merged search and outfit behavior; no model download."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from src.catalog import Catalog
from src.dataset_adaptor import write_catalog_jpeg
from src.query_matching import _autocorrect_query, _parse_query_article_type, parse_query_attrs
from src.retrieval import Retriever
from src.text_embedder import TFIDFEmbedder


class FixtureEncoder:
    def embed(self, text):
        return np.array([1, 0], dtype=np.float32)


class RecommendationChecks(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / 'original.jpg'
        rng = np.random.default_rng(21)
        Image.fromarray(rng.integers(0, 256, (80, 60, 3), dtype=np.uint8)).save(self.source)
        self.upload = root / 'different-name.jpg'
        shutil.copyfile(self.source, self.upload)
        rows = [
            ('a', 'Women Top', 'shirt', 't_shirt', 'Tshirts', 'blue', 'sporty', 'women'),
            ('copy', 'Another Top', 'shirt', 't_shirt', 'Tshirts', 'blue', 'sporty', 'women'),
            ('formal', 'Women Formal Shoes', 'shoes', 'loafers', 'Formal Shoes', 'blue', 'formal', 'women'),
            ('sports', 'Women Blue Sports Shoes', 'shoes', 'sneakers', 'Sports Shoes', 'blue', 'sporty', 'women'),
            ('kids', 'Kids Girls Sports Shoes', 'shoes', 'sneakers', 'Sports Shoes', 'blue', 'sporty', 'unisex'),
            ('men', 'Men Sports Shoes', 'shoes', 'sneakers', 'Sports Shoes', 'blue', 'sporty', 'men'),
            ('orange', 'Unisex Running Shoes', 'shoes', 'sneakers', 'Sports Shoes', 'orange', 'sporty', 'unisex'),
        ]
        self.rt = Retriever()
        md = pd.DataFrame(rows, columns=['id', 'product_name', 'category', 'garment_type', 'article_type', 'color', 'style', 'gender'])
        images = []
        for i, row in md.iterrows():
            path = root / (row['id'] + '.jpg')
            if i < 2:
                with Image.open(self.source) as raw:
                    write_catalog_jpeg(raw, (224, 224), path)
            else:
                Image.new('RGB', (224, 224), (24*i, 65, 45)).save(path)
            images.append(path)
        md['material'] = 'cotton'
        md['description'] = md['product_name'] + ' ' + md['color']
        md['image_path'] = [str(p) for p in images]
        self.rt.metadata = md
        self.rt.product_ids = md.id.tolist()
        self.rt.image_paths = images
        # Synthetic visual vectors isolate filtering from model quality.
        a = np.array([[1, 0], [1, 0], [.99, .01], [.96, .04], [.95, .05], [.9, .1], [.85, .15]], dtype=np.float32)
        self.rt.embeddings.update(clip_image=a, sbert=a)
        tf = TFIDFEmbedder(min_df=1)
        texts = md.description.tolist()
        tf.fit(texts, persist=False)
        self.rt.embeddings['tfidf'] = tf.embed_batch(texts, verbose=False)
        self.rt._txt_embedders_cache.update(tfidf=tf, sbert=FixtureEncoder())
        self.cat = Catalog(self.rt)

    def test_language_and_explicit_attributes(self):
        for query in ['purple handbag', 'floral denim sandals', 'blue sports shoes']:
            self.assertEqual(_autocorrect_query(query), (query, []))
        self.assertEqual(_autocorrect_query('bule shorts')[0], 'blue shorts')
        self.assertEqual(_parse_query_article_type('navy shorts'), ('Shorts', 'trouser'))
        self.assertEqual(_parse_query_article_type('olive backpack'), ('Backpacks', 'bag'))
        self.assertEqual(parse_query_attrs('giày thể thao xanh dương')[:2], ('blue', 'shoes'))
        self.assertEqual(parse_query_attrs('Blue collection. Article type: Handbags. Color: Purple.')[:2], ('purple', 'bag'))
        self.assertIsNone(parse_query_attrs('Tea Kwon Do shoes')[0])

    def test_text_facets_and_article(self):
        result = self.cat.search('blue sports shoes', mode='text', model_text='tfidf', filters={'gender':['women']}, top_k=2)
        self.assertEqual([r['id'] for r in result], ['sports', 'formal'])
        self.assertEqual(self.cat.search('blue shoes', filters={'category':['unknown123']}), [])

    def test_visual_excludes_uploaded_original_and_copies(self):
        for path in [self.rt.image_paths[0], self.upload]:
            with self.subTest(path=path.name):
                ids = [r['id'] for r in self.cat.search(image_path=str(path), mode='image', top_k=3)]
                self.assertEqual(len(ids), 3)
                self.assertTrue(set(ids).isdisjoint({'a', 'copy'}))
        # Offline evaluation is per product ID, and can still use its original protocol.
        raw = self.rt.search_by_image(self.rt.image_paths[0], model='clip', top_k=1, exclude=['a'])
        self.assertEqual(raw[0]['id'], 'copy')

    def test_hybrid_still_exposes_both_scores(self):
        result = self.cat.search('blue sports shoes', str(self.upload), 'hybrid', 'clip', 'tfidf',
                                 .6, {'gender':['women']}, 3)
        self.assertTrue(result)
        self.assertEqual(result[0]['id'], 'sports')
        self.assertTrue({'text_score', 'image_score'} <= result[0].keys())
        self.assertTrue(all(r['id'] not in {'a','copy'} for r in result))
        rank = self.rt.search_hybrid('blue sports shoes', self.rt.image_paths[0], .6, 'tfidf', 'clip',
                                     attribute_boost=False, top_k=4)
        for row in rank:
            self.assertAlmostEqual(row['similarity'], .6*row['text_score'] + .4*row['image_score'], places=5)

    def test_outfit_audience_color_modes_and_style(self):
        for mode, first in [('tone_on_tone','sports'), ('contrast','orange')]:
            result = self.rt.outfit_match('a', 'shoes', 5, match_mode=mode)
            self.assertEqual(result[0]['id'], first)
            self.assertEqual({r['id'] for r in result}, {'sports', 'orange', 'formal'})
            alt = next(r for r in result if r['id'] == 'formal')
            self.assertTrue(any('chưa khớp phong cách' in x for x in alt['explanation']))
        self.assertEqual(self.rt.outfit_match('a','shoes',5,filters={'gender':['men']}),[])


if __name__ == '__main__':
    unittest.main()
