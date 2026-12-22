import 'dart:convert';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/data/api_client.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

final _png = Uint8List.fromList([137, 80, 78, 71, 13, 10, 26, 10]);

Map<String, dynamic> _prediction(String key) => {
  'model_key': key,
  'pred_id': 0,
  'char': 'あ',
  'romaji': 'a',
  'latency_ms': 12.5,
  'topk': [
    {'id': 0, 'char': 'あ', 'score': 0.9},
  ],
};

void main() {
  test('predict posts multipart to /predict and parses predictions', () async {
    late http.BaseRequest seen;
    final client = MockClient((request) async {
      seen = request;
      return http.Response(
        jsonEncode({
          'predictions': [_prediction('densenet121'), _prediction('vgg16')],
        }),
        200,
        headers: {'content-type': 'application/json; charset=utf-8'},
      );
    });
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: client,
    );

    final result = await api.predict(_png, topK: 5);

    expect(seen.method, 'POST');
    expect(seen.url.toString(), 'http://localhost:8000/predict');
    expect(seen.headers['content-type'], startsWith('multipart/form-data'));
    final body = utf8.decode(
      (seen as http.Request).bodyBytes,
      allowMalformed: true,
    );
    expect(body, contains('name="top_k"'));
    expect(body, contains('name="image"'));
    expect(result.map((p) => p.modelKey), ['densenet121', 'vgg16']);
  });

  test('predict surfaces the server detail on 422', () async {
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: MockClient(
        (_) async => http.Response(
          jsonEncode({'detail': 'Ảnh trống'}),
          422,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    expect(
      () => api.predict(_png),
      throwsA(
        isA<ApiException>().having((e) => e.message, 'message', 'Ảnh trống'),
      ),
    );
  });

  test('predict reports an unreachable server clearly', () async {
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: MockClient((_) async => throw http.ClientException('refused')),
    );

    expect(
      () => api.predict(_png),
      throwsA(
        isA<ApiException>().having(
          (e) => e.message,
          'message',
          contains('máy chủ'),
        ),
      ),
    );
  });

  test('predict rejects empty images and top_k outside 1..10', () {
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: MockClient((_) async => http.Response('{}', 200)),
    );

    expect(() => api.predict(Uint8List(0)), throwsArgumentError);
    expect(() => api.predict(_png, topK: 0), throwsArgumentError);
    expect(() => api.predict(_png, topK: 11), throwsArgumentError);
  });
}
