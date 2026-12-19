import 'package:flutter/material.dart';

import 'src/app.dart';
import 'src/data/api_client.dart';

void main() => runApp(HiraganaDemoApp(api: HiraganaApi.fromEnvironment()));
