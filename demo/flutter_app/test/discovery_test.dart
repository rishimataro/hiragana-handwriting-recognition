import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/data/api_client.dart';
import 'package:hiragana_demo/src/data/discovery_io.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  test('probe accepts only a server that reports its models', () async {
    var body = '{"status":"ok","models":["resnet18"]}';
    final server = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
    addTearDown(server.close);
    server.listen((request) {
      request.response.write(body);
      request.response.close();
    });

    expect(
      await probeServer('127.0.0.1', port: server.port),
      Uri.parse('http://127.0.0.1:${server.port}'),
    );
    body = '<html>router</html>';
    expect(await probeServer('127.0.0.1', port: server.port), isNull);
  });

  test('finds the server and retries when the address is wrong', () async {
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      discover: () async => Uri.parse('http://192.168.1.5:8000'),
      client: MockClient((request) async {
        if (request.url.host == 'localhost') {
          throw http.ClientException('refused');
        }
        return http.Response(jsonEncode({'predictions': []}), 200);
      }),
    );

    expect(await api.predict(Uint8List.fromList([1])), isEmpty);
    expect(api.baseUrl, Uri.parse('http://192.168.1.5:8000'));
  });
}
