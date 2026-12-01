"""CPU contract check for the bundled NRL candidate, including mixed page outcomes."""
from base64 import b64encode
from io import BytesIO
import pandas as pd
from PIL import Image

from nemo_retriever.common.params.models import BatchTuningParams, ExtractParams, ParseParams
from nemo_retriever.common.ray_resource_hueristics import ClusterResources, Resources
from nemo_retriever.graph.ingestor_runtime import batch_tuning_to_node_overrides, build_graph
from nemo_retriever.models.local.nemotron_parse35 import ParsePageResult
from nemo_retriever.operators.extract.parse.nemotron_parse import nemotron_parse_pages
from vllm.sampling_params import SamplingParams, RepetitionDetectionParams

model = 'nvidia/Nemotron-3.5-Parse'
resources = Resources(cpu_count=112, gpu_count=8)
allocation = ClusterResources(total_resources=resources, available_resources=resources)
for enabled in (False, True):
    params = ExtractParams(method='nemotron_parse', parse=ParseParams(model=model, detect_repetition=enabled),
                           batch_tuning=BatchTuningParams(nemotron_parse_workers=8, gpu_nemotron_parse=1))
    nodes = list(build_graph(extract_params=params).roots)
    found = []
    while nodes:
        node = nodes.pop()
        if node.name == 'NemotronParseActor':
            found.append(node.operator_kwargs.get('parse_sampling_params') or {})
        nodes.extend(node.children)
    assert found == ([{'detect_repetition': True}] if enabled else [{}]), found
    override = batch_tuning_to_node_overrides(params, None, cluster_resources=allocation, extraction_mode='pdf')
    parse = override['NemotronParseActor']
    assert parse['num_gpus'] == 1 and parse['concurrency'] == 8, parse
limits = RepetitionDetectionParams(max_pattern_size=128, min_count=200, min_pattern_size=8)
assert SamplingParams(repetition_detection=limits).repetition_detection == limits


class TwoResults:
    def invoke_batch_results(self, images, *, task_prompt):
        assert len(images) == 2
        return [ParsePageResult('prefix before loop', 'repetition', 1800),
                ParsePageResult('<x_0.1><y_0.2>healthy neighbor<x_0.8><y_0.3><class_Text>', 'stop', 2)]


image = BytesIO()
Image.new('RGB', (12, 16), 'white').save(image, format='PNG')
frame = pd.DataFrame([dict(path='fixture.pdf', page_number=i, text='', page_image={
    'image_b64': b64encode(image.getvalue()).decode()}) for i in (1, 2)])
out = nemotron_parse_pages(frame, model=TwoResults(), nemotron_parse_model=model, extract_text=True)
first, second = out['nemotron_parse_v1_2']
assert first['completion']['status'] == 'failed' and first['raw_response'] == 'prefix before loop'
assert second['completion']['status'] == 'complete' and 'healthy neighbor' in out.iloc[1]['ordered_page_text'], (second, out.iloc[1]['ordered_page_text'])
print('Guard opt-in, eight TP1 reservations and mixed page outcome checks passed.')
