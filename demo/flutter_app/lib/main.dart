import 'dart:convert';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'src/app.dart';
import 'src/data/api_client.dart';
import 'src/data/models.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final report = OfficialReport.fromJson(
    jsonDecode(
          await rootBundle.loadString('assets/metrics/official_metrics.json'),
        )
        as Map<String, dynamic>,
  );
  runApp(HiraganaDemoApp(api: HiraganaApi.fromEnvironment(), report: report));
}
