# 本地全站开发与功能测试 SOP

本流程供本机开发和真实浏览器验收使用。它沿用原 `rag_chatbot` 的 API、虚拟商品服务、PostgreSQL、Redis、Qdrant 和 Neo4j 架构，另起独立 Compose 项目和数据卷，加载当前工作树源码。不要把它用于服务器部署。

## 范围和前提

- Docker Desktop 及 Compose 可用，仓库位于 `agent_stores`，作品集仓库位于它的同级目录 `../portfolio-fe`。两个仓库均使用当前工作树，包括未提交的修改。
- 本地 `.env` 配置可用的模型服务。模型及向量服务可能访问外部供应商并产生相应费用；数据库、库存、购物车、订单和模拟支付只使用本地独立服务与数据。
- 准备脚本需要本机 Python 3 和 `python-dotenv`，可使用项目已安装依赖的 Python 环境；若默认 `python3` 没有该依赖，可将下面准备命令的 `python3` 换成项目的 `.venv/bin/python`。不要输出、提交或分享密钥文件。
- 新数据卷不包含旧环境的订单、对话、知识库或图谱数据。项目内置的售后 FAQ 可以回答部分问题；需要特定文档或图谱时，应明确准备适合测试的数据，并记录来源。
- 浏览器统一使用 `127.0.0.1`，不要在同一测试会话中混用 `localhost`，以免 Cookie 跨主机导致会话不同。

## 启动

在 `agent_stores` 根目录运行：

```bash
python3 scripts/prepare_visitor_dev.py
docker compose --env-file /dev/null -p agentstore-visitor-dev -f docker-compose.visitor-dev.yml -f docker-compose.visitor-frontends.yml up -d --build
```

准备脚本仅从本地 `.env` 复制允许的模型与向量配置到权限受限的临时文件；Compose 将数据库、商品服务及 CORS 明确指向本地。首次构建需要下载基础镜像和依赖。若模型配置变更，重新执行准备脚本并重新创建 API 容器。

```bash
docker compose --env-file /dev/null -p agentstore-visitor-dev -f docker-compose.visitor-dev.yml -f docker-compose.visitor-frontends.yml up -d --force-recreate --no-deps api
```

- 独立商店：<http://127.0.0.1:3003/>
- 作品集体验页：<http://127.0.0.1:3002/projects/rag-chatbot/>
- 后端健康检查：<http://127.0.0.1:18080/health>
- 后端就绪检查：<http://127.0.0.1:18080/ready>

浏览器页面和 API 只监听本机；数据库与商品服务不映射宿主端口。作品集里的独立商店链接在此环境会跳到 3003。当前 CORS 和该跳转使用固定的 3002/3003；更换端口时需同时调整它们。API 的 `app` 源码配置了自动重载，两个前端的源码使用开发服务器热更新。修改 Python 或前端依赖、锁文件及镜像构建配置后需要重新构建；修改商品服务代码后重启该服务。

等待 `/ready` 返回成功后，可以初始化两条中英文模拟退货政策，供知识检索和引用功能测试：

```bash
docker compose --env-file /dev/null -p agentstore-visitor-dev -f docker-compose.visitor-dev.yml exec -T api python /workspace/scripts/seed_visitor_demo.py
```

该命令只在隔离服务配置下运行，使用仓库已有的模拟政策，通过正常发布与索引流程写入本地测试库，并确认文档处于 `indexed` 和 `active` 状态且当前向量集合包含对应内容。可重复执行；向量生成会调用已配置的 embedding 服务。成功导入后，仍需通过页面实际提问和展开引用确认检索链路。不要单独清空或更换向量数据卷而保留 PostgreSQL：文档记录与索引会失配，脚本会报错，需要按正常文档发布流程重建索引。

```bash
docker compose --env-file /dev/null -p agentstore-visitor-dev -f docker-compose.visitor-dev.yml -f docker-compose.visitor-frontends.yml ps
docker compose --env-file /dev/null -p agentstore-visitor-dev -f docker-compose.visitor-dev.yml -f docker-compose.visitor-frontends.yml restart commerce-provider
```

## 用浏览器进行功能验收

先确认两个页面能打开，访客对话已初始化，再按本次改动选择覆盖范围。测试应通过实际页面输入和点击完成；不要仅以 HTTP 200 或单元测试通过宣称流程正常。推荐记录输入、实际展示、关键状态及未覆盖项：

1. 选购：输入预算、用途和必要条件，检查推荐是否满足条件、价格和库存是否清楚；关注模型文字与候选卡片是否一致。
2. 比较：勾选两款商品，检查比较结果及表格；试算一件商品，确认尚未加购。
3. 组合：在已有模拟购物车商品的情况下试算组合，检查原商品仍在、预算范围与变化金额正确；按需检查替换预览。
4. 下单：加购并结算，核对报价和数量；确认下单后，付款仍需单独确认。以上均为本地模拟交易。
5. 售后：咨询退货政策并检查来源；对本地模拟订单申请整单退款，检查执行前确认和最终状态。
6. 两个入口分别核验与本次变更有关的界面；若需要响应式验收，再用浏览器窄屏检查布局和表格横向滚动。

不要把真实订单、个人资料或其他敏感信息输入测试环境。无法验证的路径应如实标记，不要把模拟模型、组件测试或桥接测试写成真实模型的浏览器验收。

## 自动功能回归

现有桥接测试通过 React/jsdom、FastAPI 路由和临时 SQLite 验证交互，使用脚本化模型并禁止外部网络。它们补充浏览器验收，不能代替真实浏览器和真实模型。
这些命令在宿主机运行，需要安装项目的 Python 测试依赖，并在两个仓库分别安装 Node 依赖；仅在 Docker 镜像中安装依赖不足以运行宿主桥接测试。

```bash
RUN_COMMERCE_BRIDGE=1 python3 -m pytest --no-cov -q app/tests/evaluation/test_guest_commerce_flow.py app/tests/evaluation/test_guest_product_journey.py -k 'test_react_confirmation_clicks_reach_guest_asgi or test_react_guest_product_journey'
RUN_COMMERCE_BRIDGE=1 COMMERCE_BRIDGE_PORTFOLIO=1 python3 -m pytest --no-cov -q app/tests/evaluation/test_guest_commerce_flow.py app/tests/evaluation/test_guest_product_journey.py -k 'test_react_confirmation_clicks_reach_guest_asgi or test_react_guest_product_journey'
```

## 停止与排查

只停止此开发项目，保留其测试数据卷：

```bash
docker compose --env-file /dev/null -p agentstore-visitor-dev -f docker-compose.visitor-dev.yml -f docker-compose.visitor-frontends.yml stop
```

用 `ps` 查看服务；必要时查看对应服务日志，但不要输出完整环境变量或密钥。端口冲突时先确认占用进程，不要停止无关服务。需要清空或迁移测试数据时，应先确认具体数据和操作范围，不能删除旧环境或其他项目的数据卷。
