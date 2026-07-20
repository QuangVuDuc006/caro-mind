# CaroMind AI

> Gomoku/Caro game tích hợp nhiều cấp độ AI, tập trung vào Minimax, Alpha-Beta Pruning, heuristic evaluation và khả năng trực quan hóa quá trình ra quyết định.

---

## 1. Mục tiêu dự án

Xây dựng một game Caro hoàn chỉnh, trong đó người chơi có thể:

- Chơi với người khác trên cùng máy.
- Chơi với AI ở nhiều cấp độ.
- Quan sát nước đi AI lựa chọn và điểm đánh giá các ô.
- Theo dõi số node AI đã duyệt, độ sâu tìm kiếm và thời gian suy nghĩ.
- So sánh hiệu quả giữa Random AI, Heuristic AI, Minimax và Alpha-Beta Pruning.

Dự án hướng tới hai mục tiêu chính:

1. Học và chứng minh hiểu biết về game tree, search algorithm và heuristic.
2. Tạo một AI project đủ hoàn chỉnh để đưa vào portfolio/CV.

---

## 2. Phạm vi phiên bản đầu tiên

### 2.1. Luật chơi

- Bàn cờ mặc định: `20 x 20`.
- Hai người chơi lần lượt đánh `X` và `O`.
- Người thắng là người tạo được 5 quân liên tiếp theo:
  - Hàng ngang.
  - Hàng dọc.
  - Đường chéo chính.
  - Đường chéo phụ.
- Phiên bản MVP có thể dùng luật đơn giản: đủ 5 quân liên tiếp là thắng.
- Luật chặn hai đầu có thể được bổ sung thành một tùy chọn riêng sau.

### 2.2. Chế độ chơi

- Người vs Người.
- Người vs AI.
- AI vs AI.

### 2.3. Cấp độ AI

- Easy: Random AI có giới hạn vùng tìm kiếm.
- Medium: Heuristic AI.
- Hard: Minimax + Alpha-Beta Pruning.
- Expert: Minimax tối ưu hoặc MCTS ở giai đoạn mở rộng.

---

## 3. Công nghệ đề xuất

### Phiên bản desktop ban đầu

- Python 3.11+
- Pygame
- Pytest
- NumPy nếu cần tối ưu thao tác trên bàn cờ

### Phiên bản web mở rộng

- Frontend: React hoặc Next.js
- Backend: FastAPI
- AI engine: Python
- Database: SQLite hoặc PostgreSQL
- Deployment: Docker

### Khuyến nghị

Bắt đầu bằng Python + Pygame để hoàn thành game logic và AI nhanh nhất. Chỉ chuyển sang web sau khi AI engine đã ổn định.

---

## 4. Kiến trúc hệ thống

```text
caromind-ai/
├── README.md
├── requirements.txt
├── main.py
├── config.py
├── game/
│   ├── __init__.py
│   ├── board.py
│   ├── rules.py
│   ├── game_state.py
│   └── move.py
├── ai/
│   ├── __init__.py
│   ├── base_agent.py
│   ├── random_agent.py
│   ├── heuristic_agent.py
│   ├── minimax_agent.py
│   ├── evaluator.py
│   ├── move_generator.py
│   └── transposition_table.py
├── ui/
│   ├── __init__.py
│   ├── pygame_app.py
│   ├── board_renderer.py
│   └── components.py
├── analytics/
│   ├── match_logger.py
│   ├── benchmark.py
│   └── visualizer.py
├── tests/
│   ├── test_board.py
│   ├── test_rules.py
│   ├── test_evaluator.py
│   ├── test_move_generator.py
│   └── test_minimax.py
└── assets/
```

---

## 5. Thiết kế các module chính

### 5.1. Board

Nhiệm vụ:

- Lưu trạng thái bàn cờ.
- Kiểm tra ô trống.
- Đặt và hoàn tác nước đi.
- Trả về danh sách nước đi hợp lệ.
- Sao chép trạng thái khi cần.

Đề xuất biểu diễn:

```python
EMPTY = 0
PLAYER_X = 1
PLAYER_O = -1
```

Bàn cờ có thể dùng:

```python
board = [[0 for _ in range(size)] for _ in range(size)]
```

Hoặc dùng NumPy khi cần benchmark tối ưu.

### 5.2. Rules

Nhiệm vụ:

- Kiểm tra chiến thắng từ nước đi cuối cùng.
- Kiểm tra hòa.
- Hỗ trợ nhiều biến thể luật.

Không nên quét toàn bộ bàn cờ sau mỗi lượt. Chỉ cần kiểm tra bốn hướng đi qua nước vừa đánh.

### 5.3. GameState

Lưu:

- Bàn cờ hiện tại.
- Người đang đến lượt.
- Lịch sử nước đi.
- Trạng thái thắng, thua hoặc hòa.
- Chế độ chơi.

### 5.4. BaseAgent

Mọi AI agent nên kế thừa cùng một interface:

```python
class BaseAgent:
    def choose_move(self, state):
        raise NotImplementedError
```

Nhờ đó UI không phụ thuộc trực tiếp vào từng thuật toán.

---

## 6. Lộ trình phát triển chi tiết

## Phase 1 — Game engine cơ bản

### Mục tiêu

Hoàn thành trò chơi Caro chưa có AI.

### Công việc

- Tạo bàn cờ 20 x 20.
- Đặt quân theo lượt.
- Kiểm tra nước đi hợp lệ.
- Kiểm tra 5 quân liên tiếp.
- Phát hiện hòa.
- Lưu lịch sử nước đi.
- Hỗ trợ undo.
- Hỗ trợ restart.

### Tiêu chí hoàn thành

- Hai người có thể chơi hết một ván.
- Không thể đánh vào ô đã có quân.
- Game xác định đúng người thắng ở cả bốn hướng.
- Undo và restart hoạt động đúng.

---

## Phase 2 — Giao diện Pygame

### Mục tiêu

Tạo giao diện desktop dễ sử dụng.

### Công việc

- Vẽ bàn cờ.
- Vẽ quân X/O hoặc quân đen/trắng.
- Highlight nước đi gần nhất.
- Hiển thị lượt hiện tại.
- Hiển thị kết quả trận đấu.
- Thêm nút restart, undo, chọn chế độ.
- Thêm màn hình chọn độ khó.

### Tiêu chí hoàn thành

- Người chơi có thể thao tác hoàn toàn bằng chuột.
- Giao diện không bị lệch khi thay đổi kích thước bàn cờ.
- Trạng thái game được phản ánh chính xác trên UI.

---

## Phase 3 — Random AI

### Mục tiêu

Tạo đối thủ AI đơn giản để kiểm tra pipeline.

### Cách làm

Không chọn ngẫu nhiên trên toàn bộ bàn cờ. Chỉ sinh các ô trống nằm trong bán kính 1–2 ô quanh quân đã có.

Ví dụ:

- Nếu bàn cờ trống, AI đánh vào trung tâm.
- Nếu đã có quân, chỉ xét các ô lân cận.

### Tiêu chí hoàn thành

- AI luôn trả về nước đi hợp lệ.
- AI không bị treo.
- AI phản hồi gần như ngay lập tức.

---

## Phase 4 — Heuristic AI

### Mục tiêu

Tạo AI biết tấn công và phòng thủ mà chưa cần Minimax.

### Cách làm

Với mỗi ô ứng viên:

1. Giả lập AI đánh vào ô đó.
2. Tính điểm tấn công.
3. Giả lập đối thủ đánh vào ô đó.
4. Tính điểm phòng thủ.
5. Kết hợp hai giá trị.

Công thức ban đầu:

```text
move_score = attack_score + defense_weight * defense_score
```

Có thể đặt:

```text
defense_weight = 1.1 đến 1.3
```

để AI ưu tiên chặn nước nguy hiểm.

### Bảng điểm heuristic tham khảo

| Mẫu quân | Điểm |
|---|---:|
| 5 quân liên tiếp | 1,000,000 |
| 4 quân hai đầu mở | 100,000 |
| 4 quân một đầu mở | 10,000 |
| 3 quân hai đầu mở | 5,000 |
| 3 quân một đầu mở | 500 |
| 2 quân hai đầu mở | 100 |
| 2 quân một đầu mở | 10 |

Các con số không phải giá trị cố định. Cần benchmark và điều chỉnh.

### Tiêu chí hoàn thành

- AI biết chặn nước thắng ngay của người chơi.
- AI biết đánh nước thắng ngay khi có thể.
- AI ưu tiên tạo chuỗi mở thay vì đánh ngẫu nhiên.

---

## Phase 5 — Minimax

### Mục tiêu

Cho AI nhìn trước nhiều lượt.

### Luồng cơ bản

```text
AI chọn nước đi
    ↓
Giả lập trạng thái mới
    ↓
Đối thủ chọn nước tốt nhất
    ↓
Tiếp tục đến độ sâu giới hạn
    ↓
Dùng heuristic đánh giá trạng thái lá
```

### Pseudocode

```python
def minimax(state, depth, maximizing):
    if depth == 0 or state.is_terminal():
        return evaluate(state)

    if maximizing:
        best = -infinity
        for move in generate_moves(state):
            state.make_move(move)
            score = minimax(state, depth - 1, False)
            state.undo_move()
            best = max(best, score)
        return best

    best = infinity
    for move in generate_moves(state):
        state.make_move(move)
        score = minimax(state, depth - 1, True)
        state.undo_move()
        best = min(best, score)
    return best
```

### Vấn đề cần xử lý

Bàn Caro có branching factor rất lớn. Tuyệt đối không duyệt toàn bộ ô trống.

Cần:

- Chỉ sinh nước gần các quân đã có.
- Xếp hạng nước đi.
- Giới hạn số ứng viên tốt nhất.
- Giới hạn độ sâu.

### Tiêu chí hoàn thành

- AI nhìn trước tối thiểu 2–3 ply.
- Không chọn nước yếu rõ ràng so với Heuristic AI.
- Không vượt quá giới hạn thời gian phản hồi đặt trước.

---

## Phase 6 — Alpha-Beta Pruning

### Mục tiêu

Giảm số node phải duyệt mà vẫn giữ nguyên kết quả Minimax.

### Công việc

- Thêm `alpha` và `beta`.
- Cắt bỏ nhánh không thể ảnh hưởng kết quả.
- Ghi lại số node đã duyệt.
- So sánh với Minimax thuần.

### Chỉ số cần hiển thị

- Số node duyệt.
- Số nhánh bị cắt.
- Thời gian suy nghĩ.
- Độ sâu tìm kiếm.
- Nước đi được chọn.

### Tiêu chí hoàn thành

- Alpha-Beta chọn cùng nước với Minimax khi cùng độ sâu và cùng thứ tự nước đi.
- Số node duyệt giảm đáng kể.
- Có benchmark minh họa rõ ràng.

---

## Phase 7 — Tối ưu AI

### 7.1. Candidate Move Generation

Chỉ lấy các ô trống gần vùng có quân.

Ví dụ:

- Radius = 1 cho early game.
- Radius = 2 khi cần chiến thuật phức tạp hơn.

### 7.2. Move Ordering

Ưu tiên duyệt:

1. Nước thắng ngay.
2. Nước chặn đối thủ thắng ngay.
3. Nước tạo 4 mở.
4. Nước chặn 4 mở.
5. Nước tạo 3 mở.
6. Các nước còn lại theo heuristic.

Move ordering tốt giúp Alpha-Beta cắt được nhiều nhánh hơn.

### 7.3. Top-K Moves

Sau khi chấm heuristic, chỉ giữ lại một số nước tốt nhất, ví dụ:

- Top 8 ở depth đầu.
- Top 6 ở depth tiếp theo.
- Top 4 ở depth sâu hơn.

### 7.4. Iterative Deepening

Tìm lần lượt:

```text
Depth 1 → Depth 2 → Depth 3 → ...
```

Nếu hết thời gian, sử dụng kết quả hoàn chỉnh gần nhất.

### 7.5. Transposition Table

Lưu kết quả trạng thái đã từng đánh giá để tránh tính lại.

Có thể dùng:

- Hash từ tuple của bàn cờ ở MVP.
- Zobrist Hashing ở phiên bản tối ưu.

### 7.6. Time Limit

Mỗi lượt AI có giới hạn, ví dụ:

- Easy: 100 ms.
- Medium: 300 ms.
- Hard: 1–2 giây.
- Expert: 3–5 giây.

---

## 7. Thiết kế hàm đánh giá

Hàm đánh giá là phần quan trọng nhất của Caro AI.

### Công thức tổng quát

```text
board_score = score(AI) - opponent_weight × score(opponent)
```

Trong đó:

```text
opponent_weight ≈ 1.05 đến 1.3
```

### Các đặc trưng cần xét

- Số chuỗi 2, 3, 4, 5 quân.
- Số đầu mở của chuỗi.
- Chuỗi bị chặn một đầu hay hai đầu.
- Các thế cờ giao nhau.
- Double threat.
- Khoảng cách tới trung tâm.
- Mật độ quân xung quanh ô.

### Double threat

AI cần nhận biết các nước tạo ra hai mối đe dọa cùng lúc, ví dụ:

- Hai đường 4 mở.
- Một đường 4 và một đường 3 mở.
- Hai đường 3 mở có khả năng phát triển.

Các thế này nên nhận điểm cao hơn tổng điểm thông thường.

---

## 8. Mức độ khó đề xuất

| Cấp độ | Thuật toán | Đặc điểm |
|---|---|---|
| Easy | Random vùng lân cận | Chơi nhanh, dễ thắng |
| Medium | Heuristic | Biết tấn công và phòng thủ |
| Hard | Minimax + Alpha-Beta | Nhìn trước nhiều lượt |
| Expert | Iterative Deepening + TT + Move Ordering | Tối ưu tốc độ và chiến thuật |

Có thể thêm sai số chủ động ở Easy và Medium để AI không quá hoàn hảo.

---

## 9. Trực quan hóa AI

Đây là phần giúp dự án nổi bật hơn một game thông thường.

### Tính năng đề xuất

- Heatmap điểm đánh giá các ô.
- Highlight các nước AI đang cân nhắc.
- Hiển thị top 5 nước đi và điểm số.
- Hiển thị đường tìm kiếm tốt nhất.
- Hiển thị node count.
- Hiển thị số lần Alpha-Beta cắt nhánh.
- Hiển thị thời gian suy nghĩ.
- Cho phép bật/tắt chế độ debug.

### Ví dụ bảng thông tin

```text
AI: Alpha-Beta
Depth: 4
Nodes explored: 18,420
Branches pruned: 7,315
Think time: 1.28s
Best move: (7, 8)
Evaluation: +14,520
```

---

## 10. Testing

## 10.1. Unit tests

### Board

- Đặt quân đúng vị trí.
- Không đặt quân vào ô đã có quân.
- Undo phục hồi đúng trạng thái.

### Rules

- Thắng ngang.
- Thắng dọc.
- Thắng chéo chính.
- Thắng chéo phụ.
- Không báo thắng với chuỗi dưới 5.
- Không nhầm khi chuỗi bị ngắt.

### Move Generator

- Không trả về ô đã có quân.
- Không trả về ô ngoài bàn cờ.
- Chỉ trả về ô trong vùng ứng viên.

### Evaluator

- 5 quân có điểm cao hơn 4 quân.
- 4 mở có điểm cao hơn 4 bị chặn.
- Nước thắng ngay có điểm lớn nhất.

### Minimax

- Chọn nước thắng ngay.
- Chặn nước thắng ngay của đối thủ.
- Alpha-Beta và Minimax cho cùng kết quả.

## 10.2. Integration tests

- Người vs AI chơi hết trận không lỗi.
- AI vs AI chạy nhiều trận liên tục.
- Restart không giữ trạng thái cũ.
- Undo trong chế độ AI hoạt động đúng.

## 10.3. Benchmark tests

- So sánh Minimax và Alpha-Beta.
- So sánh theo độ sâu.
- So sánh có và không move ordering.
- So sánh có và không transposition table.

---

## 11. Evaluation AI

Không chỉ đánh giá bằng cảm giác.

### Chỉ số chính

- Win rate.
- Draw rate.
- Loss rate.
- Thời gian trung bình mỗi nước.
- Số node trung bình mỗi lượt.
- Độ sâu đạt được.
- Tỉ lệ chặn nước thắng ngay.
- Tỉ lệ tận dụng nước thắng ngay.

### Ma trận thi đấu

Mỗi AI nên đấu nhiều trận với nhau:

| Agent A | Agent B | Số trận |
|---|---|---:|
| Random | Heuristic | 100 |
| Random | Alpha-Beta | 100 |
| Heuristic | Alpha-Beta | 100 |
| Alpha-Beta depth 2 | Alpha-Beta depth 3 | 100 |

Cần đổi bên đi trước để giảm thiên lệch.

---

## 12. Logging và phân tích

Mỗi trận có thể lưu:

```json
{
  "game_id": "uuid",
  "player_x": "human",
  "player_o": "alpha_beta_depth_3",
  "winner": "O",
  "moves": [[7, 7], [7, 8]],
  "duration_seconds": 82.4,
  "ai_nodes": 15420,
  "ai_think_time": 12.7
}
```

Dữ liệu này dùng để:

- Benchmark.
- Vẽ dashboard.
- Điều chỉnh heuristic.
- So sánh phiên bản AI.

---

## 13. Roadmap theo tuần

## Tuần 1 — Game core

- Thiết kế Board và GameState.
- Viết logic đặt quân.
- Viết kiểm tra thắng.
- Viết unit test cho rules.

**Kết quả:** chơi được trên terminal.

## Tuần 2 — Pygame UI

- Vẽ bàn cờ.
- Xử lý click chuột.
- Hiển thị thắng/thua.
- Restart và undo.

**Kết quả:** game người vs người hoàn chỉnh.

## Tuần 3 — Random và Heuristic AI

- Candidate move generation.
- Random AI.
- Heuristic evaluator.
- Chặn và tận dụng nước thắng ngay.

**Kết quả:** người chơi được với AI mức Easy và Medium.

## Tuần 4 — Minimax và Alpha-Beta

- Minimax depth-limited.
- Alpha-Beta Pruning.
- Move ordering.
- Node counter và timer.

**Kết quả:** AI mức Hard hoạt động.

## Tuần 5 — Tối ưu và benchmark

- Top-K candidate moves.
- Iterative deepening.
- Transposition table.
- AI vs AI benchmark.

**Kết quả:** có số liệu chứng minh hiệu quả tối ưu.

## Tuần 6 — Portfolio polish

- Heatmap.
- Analytics panel.
- README.
- Demo video/GIF.
- Docker hoặc đóng gói executable.

**Kết quả:** sẵn sàng đưa lên GitHub và CV.

---

## 14. MVP và phiên bản nâng cao

## MVP bắt buộc

- Bàn cờ 15 x 15.
- Người vs Người.
- Người vs AI.
- Random AI.
- Heuristic AI.
- Minimax + Alpha-Beta.
- Kiểm tra thắng đầy đủ.
- Pygame UI.
- Unit tests.
- README.

## Nâng cao

- Iterative deepening.
- Transposition table.
- Zobrist hashing.
- AI vs AI.
- Heatmap.
- MCTS.
- Q-Learning hoặc Deep Reinforcement Learning.
- Web app.
- Multiplayer online.
- Replay trận đấu.

---

## 15. Những lỗi thường gặp cần tránh

- Duyệt toàn bộ ô trống trong Minimax.
- Copy toàn bộ bàn cờ ở mọi node thay vì make/undo move.
- Hàm đánh giá chỉ đếm số quân mà không xét đầu mở.
- Không ưu tiên nước thắng hoặc chặn thắng trước.
- Tăng depth quá sớm khi move generation chưa tối ưu.
- Gắn game logic trực tiếp vào UI.
- Không có test cho các hướng chiến thắng.
- Chỉ nói AI mạnh nhưng không có benchmark.

---

## 16. Tiêu chí hoàn thành project

Dự án được xem là hoàn chỉnh khi:

- Game chạy ổn định từ đầu đến cuối.
- AI không trả về nước đi sai.
- AI Hard biết chặn và tận dụng các nước thắng trực tiếp.
- Alpha-Beta giảm số node so với Minimax thuần.
- Có ít nhất 30–50 unit tests.
- Có benchmark rõ ràng.
- Có README hướng dẫn chạy.
- Có ảnh hoặc GIF demo.
- Có mô tả kiến trúc và thuật toán.
- Có kết quả AI vs AI.

---

## 17. README nên có gì

```text
1. Giới thiệu dự án
2. Demo
3. Tính năng
4. Kiến trúc
5. Thuật toán AI
6. Hàm heuristic
7. Benchmark
8. Cài đặt
9. Hướng dẫn chạy
10. Testing
11. Roadmap
12. Hạn chế hiện tại
```

Nên có biểu đồ hoặc bảng so sánh:

- Minimax vs Alpha-Beta.
- Depth vs node count.
- AI difficulty vs win rate.

---

## 18. Cách mô tả trong CV

### Tên project

**CaroMind AI — Gomoku Game Engine with Adversarial Search**

### Mô tả ngắn

> Developed a Gomoku game engine with multiple AI agents using heuristic search, Minimax and Alpha-Beta Pruning; implemented candidate move generation, move ordering, game-state evaluation and performance benchmarking.

### Bullet points gợi ý

- Built a modular Gomoku engine supporting Human-vs-AI and AI-vs-AI gameplay.
- Implemented Minimax and Alpha-Beta Pruning with heuristic evaluation and candidate move filtering.
- Reduced search cost using move ordering, depth limits and transposition caching.
- Added automated tests and benchmarks for win detection, move validity and search performance.
- Visualized AI decisions through candidate scores, node counts and search-time metrics.

Chỉ ghi các tính năng đã thực sự hoàn thành và có thể demo.

---

## 19. Hướng phát triển thành project AI/ML mạnh hơn

Sau khi bản search-based AI hoàn chỉnh, có thể thêm:

### Monte Carlo Tree Search

So sánh MCTS với Alpha-Beta trên cùng bàn cờ.

### Reinforcement Learning

- Tabular Q-Learning cho bàn nhỏ.
- Deep Q-Network cho phiên bản mở rộng.
- Self-play để sinh dữ liệu.

### Policy/Value Network

- Model dự đoán nước đi tốt.
- Model đánh giá khả năng thắng từ trạng thái hiện tại.
- Kết hợp neural network với MCTS.

### Explainable AI

Hiển thị:

- Vì sao AI chọn ô này.
- Mối đe dọa nào đang được chặn.
- Pattern nào tạo ra điểm số cao.

---

## 20. Thứ tự triển khai khuyến nghị

```text
Game rules
    ↓
Terminal version
    ↓
Pygame UI
    ↓
Random AI
    ↓
Heuristic AI
    ↓
Candidate move generation
    ↓
Minimax
    ↓
Alpha-Beta Pruning
    ↓
Move ordering
    ↓
Benchmark
    ↓
Transposition table
    ↓
Visualization
    ↓
Portfolio polish
```

Không nên làm web, reinforcement learning hoặc MCTS trước khi game core và Alpha-Beta chạy ổn định.

---

## 21. Bước đầu tiên cần thực hiện

Bắt đầu bằng ba module:

```text
game/board.py
game/rules.py
tests/test_rules.py
```

Thứ tự:

1. Tạo bàn cờ.
2. Viết `make_move()` và `undo_move()`.
3. Viết `check_win_from(row, col)`.
4. Viết test cho bốn hướng thắng.
5. Chạy game trên terminal.
6. Chỉ làm UI sau khi toàn bộ logic trên đã pass test.

---

## Kết luận

CaroMind AI nên được phát triển như một **AI game engine có thể đo lường và giải thích**, không chỉ là một game Caro có bot.

Điểm nổi bật nhất cần hướng tới:

- Kiến trúc module rõ ràng.
- Minimax và Alpha-Beta triển khai đúng.
- Heuristic có giải thích.
- Có benchmark và số liệu.
- Có test.
- Có trực quan hóa quyết định của AI.

Nếu hoàn thành đúng roadmap này, project đủ tốt để thể hiện cả tư duy thuật toán, Python, testing, tối ưu hiệu năng và AI engineering ở mức sinh viên/junior.
