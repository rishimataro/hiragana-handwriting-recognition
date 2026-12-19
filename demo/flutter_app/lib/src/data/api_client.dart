/// HTTP client for the inference API proposed in docs/decisions/0001.
///
/// The client sends the raw drawing; DATA-04 preprocessing runs on the
/// server so the tensor matches evaluation exactly.
library;

import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import 'models.dart';

class ApiException implements Exception {
  const ApiException(this.message);

  final String message;

  @override
  String toString() => 'ApiException: $message';
}

class HiraganaApi {
  HiraganaApi({required this.baseUrl, http.Client? client})
    : _client = client ?? http.Client();

  /// Reads `--dart-define=API_BASE_URL=...`; defaults to a local server.
  factory HiraganaApi.fromEnvironment() => HiraganaApi(
    baseUrl: Uri.parse(
      const String.fromEnvironment(
        'API_BASE_URL',
        defaultValue: 'http://localhost:8000',
      ),
    ),
  );

  /// Changeable at runtime: one shared APK talks to each member's own laptop.
  Uri baseUrl;
  final http.Client _client;

  /// Parses a user-typed server address; null unless it is http(s) with a host.
  static Uri? parseServerUrl(String text) {
    final uri = Uri.tryParse(text.trim());
    final ok =
        uri != null &&
        (uri.scheme == 'http' || uri.scheme == 'https') &&
        uri.host.isNotEmpty;
    return ok ? uri : null;
  }

  Future<List<ModelPrediction>> predict(
    Uint8List png, {
    List<String>? models,
    int topK = 5,
  }) async {
    if (png.isEmpty) {
      throw ArgumentError.value(png.length, 'png', 'Image must not be empty');
    }
    if (topK < 1 || topK > 10) {
      throw ArgumentError.value(topK, 'topK', 'Must be in 1..10');
    }

    final request = http.MultipartRequest('POST', baseUrl.resolve('/predict'))
      ..fields['top_k'] = '$topK'
      ..files.add(
        http.MultipartFile.fromBytes('image', png, filename: 'drawing.png'),
      );
    if (models != null) request.fields['models'] = models.join(',');

    final http.Response response;
    try {
      response = await http.Response.fromStream(await _client.send(request));
    } on http.ClientException {
      throw ApiException('Không kết nối được server nhận dạng tại $baseUrl');
    }

    final Object? body;
    try {
      body = jsonDecode(utf8.decode(response.bodyBytes));
    } on FormatException {
      throw ApiException(
        'Server trả về dữ liệu không đọc được (${response.statusCode})',
      );
    }

    if (response.statusCode != 200) {
      final detail = body is Map<String, dynamic> ? body['detail'] : null;
      throw ApiException(
        detail is String ? detail : 'Server báo lỗi ${response.statusCode}',
      );
    }

    final predictions = (body as Map<String, dynamic>)['predictions'] as List;
    return [
      for (final p in predictions)
        ModelPrediction.fromJson(p as Map<String, dynamic>),
    ];
  }
}
