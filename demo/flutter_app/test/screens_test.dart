import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:hiragana_demo/src/app.dart';
import 'package:hiragana_demo/src/data/api_client.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

HiraganaApi apiReturning(http.Response response) => HiraganaApi(
  baseUrl: Uri.parse('http://localhost:8000'),
  client: MockClient((_) async => response),
);

Map<String, dynamic> pred(String key, int id, String char) => {
  'model_key': key,
  'pred_id': id,
  'char': char,
  'romaji': id == 0 ? 'a' : 'o',
  'latency_ms': 18.4,
  'topk': [
    {'id': id, 'char': char, 'score': 0.93},
  ],
};

Future<void> pumpApp(WidgetTester tester, HiraganaApi api) async {
  tester.view.physicalSize = const Size(1280, 900);
  tester.view.devicePixelRatio = 1;
  addTearDown(tester.view.reset);
  await tester.pumpWidget(HiraganaDemoApp(api: api));
}

Future<void> drawStroke(WidgetTester tester) async {
  final canvas = find.byKey(const Key('ink-canvas'));
  final gesture = await tester.startGesture(tester.getCenter(canvas));
  await gesture.moveBy(const Offset(40, 30));
  await gesture.moveBy(const Offset(20, 40));
  await gesture.up();
  await tester.pump();
}

Future<void> recognize(WidgetTester tester) async {
  await tester.runAsync(() async {
    await tester.tap(find.text('Nhận dạng'));
    await Future<void>.delayed(const Duration(milliseconds: 200));
  });
  await tester.pumpAndSettle();
}

void main() {
  testWidgets('asks for a drawing before calling the server', (tester) async {
    var called = false;
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: MockClient((_) async {
        called = true;
        return http.Response('{}', 200);
      }),
    );
    await pumpApp(tester, api);

    await tester.tap(find.text('Nhận dạng'));
    await tester.pump();

    expect(find.text('Vẽ một chữ trước khi nhận dạng'), findsOneWidget);
    expect(called, isFalse);
  });

  testWidgets('shows four results and the consensus stamp', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({
            'predictions': [
              pred('vgg16', 0, 'あ'),
              pred('mobilenetv3_small', 0, 'あ'),
              pred('resnet18', 0, 'あ'),
              pred('densenet121', 0, 'あ'),
            ],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    await drawStroke(tester);
    await recognize(tester);

    expect(find.byKey(const Key('consensus-stamp')), findsOneWidget);
    expect(find.text('Cả 4 model cùng đọc là あ'), findsOneWidget);
    expect(find.text('MobileNetV3-Small'), findsWidgets);
    expect(find.textContaining('18.4 ms'), findsNWidgets(4));
    // The four library models the server did not load keep an empty slot.
    expect(find.text('Chưa có checkpoint trên server'), findsNWidgets(4));
    // Cards follow the fixed model order, whatever order the server returns.
    final names = ['DenseNet-121', 'ResNet-18', 'MobileNetV3-Small', 'VGG-16'];
    final pos = [for (final n in names) tester.getTopLeft(find.text(n))];
    final readingOrder = [...pos]
      ..sort(
        (a, b) => a.dy != b.dy ? a.dy.compareTo(b.dy) : a.dx.compareTo(b.dx),
      );
    expect(readingOrder, pos);
    expect(find.text('So sánh'), findsNothing);
  });

  testWidgets('names library models next to their own version', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({
            'predictions': [
              pred('vgg16_torchvision', 0, 'あ'),
              pred('vgg16', 0, 'あ'),
            ],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    await drawStroke(tester);
    await recognize(tester);

    final own = tester.getTopLeft(find.text('VGG-16'));
    final library = tester.getTopLeft(find.text('VGG-16 · TorchVision'));
    expect(own.dy < library.dy || own.dx < library.dx, isTrue);
  });

  testWidgets('shows disagreement without the stamp', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({
            'predictions': [pred('densenet121', 0, 'あ'), pred('vgg16', 4, 'お')],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    await drawStroke(tester);
    await recognize(tester);

    expect(find.byKey(const Key('consensus-stamp')), findsNothing);
    expect(find.text('Các model đọc khác nhau'), findsOneWidget);
  });

  testWidgets('sends requests to the server address typed in the app', (
    tester,
  ) async {
    Uri? sentTo;
    final api = HiraganaApi(
      baseUrl: Uri.parse('http://localhost:8000'),
      client: MockClient((request) async {
        sentTo = request.url;
        return http.Response(
          jsonEncode({
            'predictions': [pred('densenet121', 0, 'あ')],
          }),
          200,
          headers: {'content-type': 'application/json; charset=utf-8'},
        );
      }),
    );
    await pumpApp(tester, api);

    await tester.tap(find.byTooltip('Địa chỉ server'));
    await tester.pumpAndSettle();
    await tester.enterText(find.byType(TextField), 'không phải url');
    await tester.tap(find.text('Lưu'));
    await tester.pumpAndSettle();
    expect(find.textContaining('http://<IP>:8000'), findsWidgets);

    await tester.enterText(find.byType(TextField), ' http://192.168.1.5:8000 ');
    await tester.tap(find.text('Lưu'));
    await tester.pumpAndSettle();
    expect(find.byType(AlertDialog), findsNothing);

    await drawStroke(tester);
    await recognize(tester);
    expect(sentTo, Uri.parse('http://192.168.1.5:8000/predict'));
  });

  testWidgets('shows the server error in place of results', (tester) async {
    await pumpApp(
      tester,
      apiReturning(
        http.Response(
          jsonEncode({'detail': 'Ảnh trống'}),
          422,
          headers: {'content-type': 'application/json; charset=utf-8'},
        ),
      ),
    );

    await drawStroke(tester);
    await recognize(tester);

    expect(find.text('Ảnh trống'), findsOneWidget);
  });
}
