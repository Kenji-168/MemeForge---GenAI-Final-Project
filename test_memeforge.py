"""Offline regression tests. No network or real credentials required."""
import importlib.util
import json
import sys
import types
import unittest
from io import BytesIO
from unittest.mock import Mock

from PIL import Image, ImageChops

# Permit offline testing on machines without the Groq SDK. This stub exists only
# in the test process, and is never used by the deployed app.
if importlib.util.find_spec('groq') is None:
    sys.modules['groq'] = types.SimpleNamespace(Groq=Mock())

from ai_engine import analyze_image, generate_captions, generate_transformations, encode_image
from meme_renderer import combine_images, render_variations, render_meme, export_meme
from image_transformer import transform_image, limit


def fake_client(content, model='test-model'):
    client = Mock()
    client.chat.completions.create.return_value = types.SimpleNamespace(
        model=model, choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content), finish_reason='stop')],
        usage=types.SimpleNamespace(prompt_tokens=10, completion_tokens=20, total_tokens=30))
    return client


class MemeForgeTests(unittest.TestCase):
    def setUp(self):
        self.images = [Image.new('RGB', (320, 420), c) for c in ('#557799', '#aa8844', '#779955')]
        self.ref = combine_images(self.images)
        self.variants = [dict(top_text=f'EXAM {i}', bottom_text='I WILL WING IT', title=f'Variant {i}', settings={'effect': e, 'rotation': 7, 'zoom': 1.1}) for i,e in enumerate(['grayscale','sepia','pixelate','none'])]

    def test_composition(self):
        self.assertEqual(self.ref.size, (960,420))
        self.assertEqual(combine_images(self.images, 'Vertical').size, (320,1260))
        self.assertEqual(combine_images(self.images[:1]).size, self.images[0].size)
        with self.assertRaises(ValueError): combine_images([])

    def test_all_modes_and_png(self):
        for arrangement in ('Horizontal','Vertical'):
            ref = combine_images(self.images, arrangement)
            for mode in ('Caption-based','Image Transformation','Combined'):
                outputs = render_variations(ref,self.variants,mode)
                self.assertEqual(len(outputs),4)
                for output in outputs:
                    with Image.open(BytesIO(export_meme(output))) as decoded:
                        self.assertEqual(decoded.format,'PNG')
                        self.assertLessEqual(max(decoded.size),1600)

    def test_transformation_only_has_no_caption(self):
        v = self.variants[0]
        result = render_variations(self.ref,[v],'Image Transformation')[0]
        self.assertIsNone(ImageChops.difference(result,transform_image(self.ref,v['settings'])).getbbox())

    def test_panel_dialogue(self):
        v = dict(self.variants[0], panel_texts=['WHAT?','MM PIZZA','PIZZA!'])
        for mode in ('Caption-based','Combined'):
            for arrangement in ('Horizontal','Vertical'):
                result = render_variations(self.ref,[v],mode,self.images,arrangement)[0]
                self.assertLessEqual(max(result.size),1600)
                self.assertEqual(Image.open(BytesIO(export_meme(result))).format,'PNG')
        with self.assertRaises(ValueError): render_variations(self.ref,[self.variants[0]],'Combined',self.images)

    def test_caption_size_and_normalization(self):
        a=render_meme(self.images[0], 'I’M READY', 'EXAM—TOMORROW', .65)
        b=render_meme(self.images[0], 'I’M READY', 'EXAM—TOMORROW', 1.35)
        self.assertIsNotNone(ImageChops.difference(a,b).getbbox())

    def test_numeric_limits(self):
        self.assertEqual(limit(float('nan'),0,2,1),1)
        self.assertEqual(limit('bad',0,2,1),1)
        self.assertEqual(limit(100,0,2,1),2)

    def test_image_encoding(self):
        c=fake_client('Three colorful panels.')
        self.assertEqual(analyze_image(c,self.ref), 'Three colorful panels.')
        self.assertTrue(encode_image(self.ref).startswith('data:image/jpeg;base64,'))

    def test_caption_response_validation(self):
        c=fake_client(json.dumps({'variations':self.variants}))
        self.assertEqual(len(generate_captions(c,'Three panels','Exam','Relatable')),4)
        bad=fake_client('{"variations":[]}')
        with self.assertRaises(ValueError): generate_captions(bad,'x','y','Absurd')

    def test_transform_and_panel_responses(self):
        variants=[dict(v,panel_texts=['A','B','C']) for v in self.variants]
        c=fake_client(json.dumps({'variations':variants}))
        self.assertEqual(len(generate_captions(c,'x','y','Absurd',panel_count=3)),4)
        self.assertEqual(len(generate_transformations(c,'x','y','Absurd','Combined',panel_count=3)),4)
        self.assertEqual(generate_transformations(c,'x','y','Absurd','Image Transformation')[0]['top_text'],'')
        bad=fake_client(json.dumps({'variations':self.variants}))
        with self.assertRaises(ValueError): generate_transformations(bad,'x','y','Absurd','Combined',panel_count=3)

    def test_failed_api(self):
        c=fake_client('ok')
        c.chat.completions.create.side_effect=RuntimeError('simulated failure')
        with self.assertRaises(RuntimeError): analyze_image(c,self.ref)

if __name__ == '__main__': unittest.main(verbosity=2)
