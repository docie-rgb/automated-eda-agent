# 외부 패키지 고지

이 저장소는 외부 패키지의 소스나 실행 파일을 **포함하지 않는다.** 아래 패키지는 `pip install`로 각 배포처에서 설치되며, 저작권과 라이선스는 각 저작자에게 있다. 이 저장소의 코드에 적용되는 MIT 라이선스([LICENSE](LICENSE))는 외부 패키지에 적용되지 않는다.

2026-12-30에 Windows, Python 3.13 환경에 설치된 패키지의 메타데이터와 라이선스 파일로 확인했다. 법률 검토는 아니다.

## 직접 사용하는 패키지

| 패키지 | 버전 | 라이선스 | 저작권 표시 |
|---|---|---|---|
| langgraph | 1.3.6 | MIT | Copyright (c) 2024 LangChain, Inc. |
| langchain | 1.7.1 | MIT | Copyright (c) LangChain, Inc. |
| langchain-anthropic | 1.9.3 | MIT | Copyright (c) 2023 LangChain, Inc. |
| anthropic | 2.25.0 | Apache-2.0 | Copyright 2023 Anthropic, PBC. |
| pandas | 3.1.2 | BSD-3-Clause | Copyright (c) 2008-2011 AQR Capital Management, LLC, Lambda Foundry, Inc. and PyData Development Team; Copyright (c) 2011-2026 Open source contributors |
| numpy | 2.6.0 | BSD-3-Clause AND 0BSD AND MIT AND CC0-1.0 | Copyright (c) 2005-2026 NumPy Developers |
| scipy | 1.18.1 | BSD-3-Clause | Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers |
| plotly | 7.3.0 | MIT | Copyright (c) 2016-2026 Plotly Technologies Inc. |
| streamlit | 1.69.0 | Apache-2.0 | Snowflake Inc. (패키지 메타데이터의 저작자) |
| pydantic | 2.14.4 | MIT | Copyright (c) 2017 to present Pydantic Services Inc. and individual contributors |
| openpyxl | 3.1.5 | MIT | Copyright (c) 2010 openpyxl |
| python-dotenv | 1.2.5 | BSD-3-Clause | Copyright (c) 2014 Saurabh Kumar (python-dotenv), 2013 Ted Tieken (django-dotenv-rw), 2013 Jacob Kaplan-Moss (django-dotenv) |
| pytest | 9.2.0 | MIT | Copyright (c) 2004 Holger Krekel and others |

## 함께 설치되는 패키지

| 라이선스 | 패키지 |
|---|---|
| Apache-2.0 | distro 1.9.0, opentelemetry-api 1.46.2, pyarrow 26.0.1, pydeck 0.9.4, python-multipart 0.0.37, requests 2.34.2, requests-toolbelt 1.0.0, tenacity 9.2.1, tzdata 2026.6, watchdog 7.1.1 |
| Apache-2.0 OR BSD-2-Clause | packaging 26.4 |
| Apache-2.0 OR MIT | ormsgpack 1.13.1 |
| BSD-2-Clause | Pygments 2.21.1, xxhash 4.1.0 |
| BSD-3-Clause | altair 6.4.0, click 8.5.1, colorama 0.4.6, httpcore 1.0.9, httpcore2 2.18.4, httpx 0.29.0, idna 3.22, itsdangerous 2.2.0, Jinja2 3.1.6, jsonpatch 1.49, jsonpointer 3.13, MarkupSafe 3.0.4, protobuf 7.37.1, python-dateutil 4.0.0, starlette 1.11.2, uuid_utils 1.3.0, uvicorn 0.58.0, websockets 17.4, zstandard 0.26.0 |
| BSD-3-Clause AND MIT | httpx2 2.18.4 |
| MIT | annotated-types 0.9.0, anyio 4.17.0, attrs 26.1.0, charset-normalizer 3.5.3, docstring_parser 0.18.0, et_xmlfile 2.0.0, h11 0.16.0, iniconfig 2.3.1, jiter 0.21.0, jsonschema 4.26.0, jsonschema-specifications 2025.9.1, langchain-core 1.9.8, langchain-protocol 0.0.22, langgraph-checkpoint 4.4.2, langgraph-prebuilt 1.2.0, langgraph-sdk 0.4.17, langsmith 0.18.4, narwhals 2.31.0, pluggy 1.7.0, pydantic_core 2.50.5, PyYAML 6.0.5, referencing 0.37.0, rpds-py 2026.12.2, truststore 0.10.5, typing-inspection 0.4.5, urllib3 2.8.1 |
| MIT OR Apache-2.0 | sniffio 1.3.1 |
| MIT-CMU | pillow 13.0.0 |
| MPL-2.0 | certifi 2026.11.20 |
| MPL-2.0 AND (Apache-2.0 OR MIT) | meteorjson 3.13.0 |
| PSF-2.0 | typing_extensions 4.16.0 |

## 검토 결과

- 패키지 메타데이터에 GPL, AGPL, LGPL로 표시된 패키지는 없다.
- certifi와 meteorjson의 일부는 MPL-2.0이다. 수정하지 않고 라이브러리로만 사용하므로 이 저장소의 코드를 MPL로 공개할 의무는 생기지 않는다. 두 패키지의 파일을 고쳐 배포한다면 그 파일은 MPL-2.0으로 공개해야 한다.
- Apache-2.0 패키지 중 pyarrow, requests, anthropic은 별도 고지 파일(NOTICE)을 포함한다.
- numpy, scipy, pandas의 배포 파일에는 OpenBLAS와 GCC 런타임(GPL-3.0, 런타임 예외 조항 적용) 등 다른 라이선스의 구성 요소가 들어 있다. 전문은 각 패키지의 라이선스 파일에 있다.
- **컨테이너 이미지나 설치 파일처럼 패키지를 묶어서 배포할 때는** 각 패키지의 LICENSE와 NOTICE 원문을 함께 넣어야 한다. 원문은 가상환경의 `site-packages/<패키지>.dist-info/`에 있다.

## 데이터와 모델 출력

- `data/samples/`는 `data/generate_samples.py`가 만든 합성 데이터이며 외부 데이터를 포함하지 않는다.
- `results/final/`의 보고서 문장과 `output/`의 시험 실행(trial) 문장은 Claude(Anthropic)가 생성했다. 모의 실행(mock) 문장은 이 저장소의 규칙 코드가 만들었다.
- `output/benchmarks/trial*/comparison.html`은 열 때 Plotly.js(MIT)를 CDN에서 불러온다.
- 이 프로젝트는 Anthropic, LangChain, Streamlit과 제휴하거나 보증을 받은 것이 아니다.
