/// HTTP client for the inference API proposed in docs/decisions/0001.
///
/// The client sends the raw drawing; DATA-04 preprocessing runs on the
/// server so the tensor matches evaluation exactly.
library;

import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import 'discovery_web.dart' if (dart.library.io) 'discovery_io.dart';
import 'models.dart';

class ApiException implements Exception {
  const ApiException(this.message);

  final String message;

  @override
  String toString() => 'ApiException: $message';
}

class HiraganaApi {
  HiraganaApi({required this.baseUrl, http.Client? client, this.discover})
    : _client = client ?? http.Client();

  /// Looks for the server when [baseUrl] does not answer.
  final Future<Uri?> Function()? discover;

  /// Reads `--dart-define=API_BASE_URL=...`; defaults to a local server.
  factory HiraganaApi.fromEnvironment() => HiraganaApi(
    baseUrl: Uri.parse(
      const String.fromEnvironment(
        'API_BASE_URL',
        defaultValue: 'http://localhost:8000',
      ),
    ),
    discover: findServer,
  );

  /// Changes when discovery finds the server: one APK talks to any laptop.
  Uri baseUrl;
  final http.Client _client;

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

    Future<http.Response?> send() async {
      final request = http.MultipartRequest('POST', baseUrl.resolve('/predict'))
        ..fields['top_k'] = '$topK'
        ..files.add(
          http.MultipartFile.fromBytes('image', png, filename: 'drawing.png'),
        );
      if (models != null) request.fields['models'] = models.join(',');
      try {
        return await _client
            .send(request)
            .then(http.Response.fromStream)
            .timeout(const Duration(seconds: 60));
      } on http.ClientException {
        return null;
      } on TimeoutException {
        return null;
      }
    }

    var response = await send();
    if (response == null) {
      final found = await discover?.call();
      if (found != null && found != baseUrl) {
        baseUrl = found;
        response = await send();
      }
    }
    if (response == null) {
      throw const ApiException(
        'Không kết nối được máy chủ nhận dạng. Hãy kiểm tra Wi-Fi rồi thử lại',
      );
    }

    final Object? body;
    try {
      body = jsonDecode(utf8.decode(response.bodyBytes));
    } on FormatException {
      throw ApiException(
        'Máy chủ phản hồi không hợp lệ (${response.statusCode})',
      );
    }

    if (response.statusCode != 200) {
      final detail = body is Map<String, dynamic> ? body['detail'] : null;
      throw ApiException(
        detail is String ? detail : 'Máy chủ báo lỗi ${response.statusCode}',
      );
    }

    final predictions = (body as Map<String, dynamic>)['predictions'] as List;
    return [
      for (final p in predictions)
        ModelPrediction.fromJson(p as Map<String, dynamic>),
    ];
  }
}
