```bash
uv run python scripts/run_pipeline.py --scenario sms
```

![alt text](image.png)
![alt text](image-1.png)

```bash
uv run python scripts/run_pipeline.py --scenario email
```

![alt text](image-2.png)
![alt text](image-3.png)

```bash
uv run python scripts/run_pipeline.py --scenario combined
```

![alt text](image-4.png)
![alt text](image-5.png)

```bash
uv run python scripts/run_pipeline.py --scenario transfer
```

![alt text](image-6.png)
![alt text](image-7.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --max-features 1000
```

![alt text](image-8.png)
![alt text](image-9.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --max-features 2000
```

![alt text](image-10.png)
![alt text](image-11.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --max-features 5000
```

![alt text](image-12.png)
![alt text](image-13.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --token-pattern "(?u)\\b\\w+\\b"
```

![alt text](image-14.png)
![alt text](image-15.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --token-pattern "(?u)\\b[A-Za-z]{2,}\\b"
```

![alt text](image-16.png)
![alt text](image-17.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --token-pattern "(?u)\\S+"
```

![alt text](image-18.png)
![alt text](image-19.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --stop-words english
```

![alt text](image-20.png)
![alt text](image-21.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --lowercase false
```

![alt text](image-22.png)
![alt text](image-23.png)

```bash
uv run python scripts/run_pipeline.py --scenario sms --optimize
```

![alt text](image-24.png)
![alt text](image-25.png)

```bash
uv run python scripts/run_pipeline.py --scenario email --optimize
```

![alt text](image-26.png)
![alt text](image-27.png)

```bash
uv run python scripts/run_pipeline.py --scenario combined --optimize
```
