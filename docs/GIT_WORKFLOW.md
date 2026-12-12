# Gitflow của nhóm Hiragana

Tài liệu chuẩn cho branch, commit, Pull Request và phát hành. Phân công, task và bàn giao ML nằm trong [TEAM_WORKFLOW.md](TEAM_WORKFLOW.md); quick start tại [CONTRIBUTING.md](../CONTRIBUTING.md).

## Mô hình áp dụng

Gitflow rút gọn cho nhóm bốn người: `main` giữ mốc ổn định, `develop` tích hợp, feature branch ngắn theo task. Chỉ tạo hotfix khi cần; chưa cần branch `release/*` riêng trong lịch học phần hiện tại.

```mermaid
flowchart LR
    M[main: mốc ổn định] -->|tạo develop một lần| D[develop: tích hợp]
    D -->|nhận task| F[feature/task-id-slug]
    F -->|PR + CI + review; squash| D
    D -->|PR phát hành; merge commit| M
    M -->|lỗi mốc ổn định| H[hotfix/task-id-slug]
    H -->|PR + review| M
    M -->|PR đồng bộ sau hotfix| D
```

| Branch | Tạo từ | PR đích | Quy tắc |
|---|---|---|---|
| `main` | Branch hiện có | — | Không phát triển trực tiếp; chứa mốc demo/báo cáo đã kiểm chứng |
| `develop` | `main`, tạo một lần | `main` | Tích hợp task đã review; tránh để lỗi kéo dài |
| `feature/<task-id>-<slug>` | `develop` mới nhất | `develop` | Một task chính, phạm vi nhỏ, owner theo issue |
| `fix/<task-id>-<slug>` | `develop` | `develop` | Sửa lỗi tích hợp có task/issue xác định |
| `docs/<task-id>-<slug>` | `develop` | `develop` | Thay đổi chỉ tài liệu của task đã có |
| `hotfix/<task-id>-<slug>` | `main` | `main`, rồi đồng bộ `main` → `develop` | Chỉ dùng khi cần sửa mốc ổn định ngay |

Tên branch dùng chữ thường, dấu `-`, có Task ID: `feature/data-02-label-mapping`, `feature/train-01-loop`, `feature/res-01-architecture`. Branch rộng đã tồn tại như `feature/data-pipeline` được giữ tới khi task hiện tại tích hợp; từ task sau dùng quy tắc mới. Không đổi `branch` trong JSON/CSV đã duyệt chỉ để sửa ví dụ tên branch; các giá trị đó là gợi ý cũ, ghi branch thực tế trên PR.

Không tạo sẵn branch cho cả 65 task. Một người có thể có nhiều branch, nhưng chỉ nên có một task code chính đang `In progress`. Không dùng branch cá nhân tồn tại suốt dự án để gom nhiều task không liên quan.

## Trạng thái áp dụng thực tế

Kiểm tra ngày 12/12/2026: remote chỉ có `main`, chưa protected; `develop` chưa được tạo. Workspace local đang ở `feature/data-pipeline`, có DATA-01 chưa commit và tài liệu đã staged từ trước. Những lệnh bên dưới là quy trình áp dụng, **chưa được thực hiện để đổi remote/settings trong phiên viết quy trình**.

Chỉ bắt đầu feature mới từ `develop` sau khi admin tạo branch đó và đưa các tài liệu workflow lên base branch. **Ngoại lệ bootstrap:** PR bàn giao DATA-01 cùng Gitflow hiện tại từ `feature/data-pipeline` vào `main`, vì develop chưa tồn tại. PR này vẫn cần CI/review, không tự merge. Sau khi PR bootstrap được chấp thuận và merge, admin tạo develop từ main đã có quy trình; các task tiếp theo PR vào develop. Không tự merge/pull main vào checkout đang bẩn.

## Bắt đầu một task

Trước khi đổi branch, `git status` phải sạch. Nếu đang có công việc chưa lưu, commit đúng task trên branch hiện tại hoặc lưu bản dự phòng có kiểm tra; không dùng `reset --hard`, `clean -fd`, checkout cưỡng bức hoặc stash/drop mù quáng. Kiểm tra cả file staged, unstaged và untracked, đặc biệt khi nhiều tác vụ dùng chung workspace.

Sau khi `origin/develop` đã tồn tại:

```powershell
git status --short --branch
git fetch origin
git switch develop
git pull --ff-only origin develop
git switch -c feature/data-02-label-mapping
```

Nếu máy chưa có local `develop`, dùng `git switch --track origin/develop` thay cho `git switch develop` trong lần đầu. Không chạy cả hai nhánh hướng dẫn liên tiếp.

Ghi trên issue/Project: task nhận, branch thực tế, kế hoạch ngắn và dependency còn chờ. Ngày bắt đầu có thể cho phép chuẩn bị song song; dependency vẫn phải đạt trước nghiệm thu. Không đổi deadline/priority/assignee chỉ vì thấy bị chặn.

## Commit và push công việc

Commit theo `<type>: <task-id> <mô tả>`, ví dụ `feat: DATA-02 add verified source label mapping`. Types: `feat`, `fix`, `refactor`, `docs`, `test`, `chore`, `perf`, `ci`.

Stage theo đường dẫn/hunk của task; đọc `git diff --cached` trước commit. Không dùng `git add .` khi workspace đang chứa tài liệu hoặc task khác.

```powershell
git diff
git add src/data/preprocessing.py tests/test_preprocessing.py
git diff --cached --check
git diff --cached
git commit -m "feat: DATA-04 add shared preprocessing"
git push -u origin HEAD
```

Đây là ví dụ cho task DATA-04, không phải lệnh để stage thay đổi DATA-01 hiện tại. Trước commit chạy kiểm tra phù hợp, không commit dataset/weights/secrets. AI agent chỉ commit/push khi người dùng giao rõ hành động đó.

Nếu `git push` bị từ chối do remote có commit mới, fetch và đọc log/diff trước; không force push để vượt lỗi. Nếu cần cập nhật feature đã chia sẻ, merge `origin/develop` vào feature thay vì rewrite lịch sử.

```powershell
git status --short --branch
git fetch origin
git merge origin/develop
# Nếu có conflict: giải quyết và kiểm tra lại trước khi commit/push.
```

Chỉ rebase một branch riêng chưa chia sẻ khi hiểu tác động. Không rebase/force-push `main` hoặc `develop`; không rebase branch của thành viên khác.

## Pull Request và nghiệm thu

1. Tạo Draft PR sớm nếu cần phối hợp API; chọn base `develop` và compare đúng feature. Dùng [PR template](../.github/pull_request_template.md).
2. Title có Task ID và hành vi cụ thể: `feat: DATA-02 add verified label mapping`. Body dùng `Refs #2`; ghi input/output, contract bị ảnh hưởng, lệnh kiểm tra và kết quả thực.
3. Author tự đọc diff, xóa output notebook nhạy cảm, kiểm tra file lớn/secrets, ghi hạn chế. Không coi fixture test là bằng chứng full training.
4. Chuyển khỏi Draft khi đủ điều kiện review; yêu cầu ít nhất **một thành viên khác author** approve. Reviewer chính theo bảng nhóm; cần thêm owner nếu sửa module/API người khác.
5. CI phải xanh, thảo luận đã xử lý và Acceptance Criteria có bằng chứng. Nếu PR chỉ hoàn thành một phần task, ghi rõ phần còn thiếu và giữ task mở.
6. Author cập nhật branch khi base thay đổi; chạy lại test/CI sau giải quyết conflict. Review mới khi thay đổi làm mất hiệu lực kết quả review cũ.
7. Người có quyền merge, khác author khi khả thi, thực hiện **Squash and merge** feature/fix/docs vào develop. Dùng title squash theo conventional commit + Task ID.
8. Sau merge, chạy smoke tích hợp tương ứng trên commit develop; owner/reviewer nghiệm thu task rồi cập nhật Project/issue theo [quy trình nhóm](TEAM_WORKFLOW.md).
9. Xóa remote feature branch đã merge khi không còn ai sử dụng; fetch/prune và xóa local sau khi xác nhận không còn commit chưa push. Không xóa branch dài hạn.

GitHub chỉ xử lý closing keywords theo luồng default branch; với feature PR vào `develop`, nhóm dùng `Refs #N`, không dựa vào `Closes #N` để đóng issue. Sau nghiệm thu trên develop, người phụ trách có thể đóng issue thủ công và đưa Project sang Done. Task phát hành cuối vẫn cần nghiệm thu trên main. [GitHub: linking PRs to issues](https://docs.github.com/en/issues/tracking-your-work-with-issues/using-issues/linking-a-pull-request-to-an-issue)

## Mốc ổn định và hotfix

Khi develop đạt mốc: tối thiểu fixture E2E phù hợp, notebook/demo cần bàn giao được chạy trên runtime sạch, config/mapping/split/version đã đối chiếu, không có blocker P0 trong phạm vi mốc. Integration Lead tạo PR `develop` → `main`, liệt kê task đã nghiệm thu, commit/config/artifacts, kết quả kiểm tra và hạn chế.

Dùng **Create a merge commit** cho develop → main để giữ quan hệ lịch sử hai branch. Không squash một branch develop tồn tại lâu vào main. Không bật linear-history-only nếu áp dụng merge commit này. Khi main có thay đổi nội dung chưa nằm trong develop, chẳng hạn hotfix, tạo PR `main` → `develop`; không push thẳng để đồng bộ. Chỉ có merge commit phát hành mới mà không có diff nội dung thì không tạo PR đồng bộ rỗng.

Tag chỉ gắn sau khi mốc main được kiểm chứng, ví dụ `v0.1.0-data` hoặc `v1.0.0-final`; tag chỉ trỏ mã nguồn, không thay checkpoint/dataset version. Các tên này là ví dụ, chưa có release đã tạo. Việc tạo tag/release cần người được giao phụ trách thực hiện, không tự xuất bản.

Hotfix từ main vẫn cần test và review; sau merge main, đồng bộ lại develop trước feature tiếp theo. Không dùng hotfix làm đường vòng tránh review hoặc để phát triển tính năng mới.

## Thiết lập GitHub cho admin

Đây là cấu hình đề xuất cụ thể để admin áp dụng sau khi review tài liệu; không phải settings đã bật:

| Mục | Giá trị |
|---|---|
| Default branch | Giữ `main` |
| Branch dài hạn | `main`, `develop` |
| PR trước merge | Bắt buộc trên cả hai branch |
| Approval | Ít nhất 1 người khác author; dismiss approval cũ khi code thay đổi đáng kể |
| Checks | Bắt buộc check CI thực tế của workflow `Scaffold checks`; xác minh tên check từ một run thành công trước khi chọn |
| Base cập nhật | Có thể bật strict up-to-date cho PR vào develop; không bật strict freshness cho main trong luồng phát hành này |
| Conversations | Phải resolve trước merge |
| Force push / xóa branch dài hạn | Không cho phép |
| Merge methods | Cho phép squash và merge commit; quy định dùng theo loại PR ở trên |
| Linear history | Không bật cho luồng merge commit main/develop |
| CODEOWNERS | Dùng để gợi ý/request reviewer; chưa bắt buộc code-owner approval riêng |

Không bật bắt buộc ký commit hoặc ràng buộc chỉ một tài khoản merge khi nhóm chưa thiết lập công cụ tương ứng. Không đổi quyền collaborator, Project fields hoặc deadline trong quá trình áp dụng Gitflow.

Main vẫn bắt buộc PR, CI và approval, nhưng không ép develop phải chứa release merge commit vừa tạo trên main khi không có diff nội dung. Nếu bật strict up-to-date trên main, admin phải thiết kế thêm cách đồng bộ ancestry; cấu hình đó nằm ngoài Gitflow rút gọn hiện tại. Hotfix có thay đổi nội dung trên main vẫn phải PR đồng bộ về develop trước vòng phát hành tiếp theo.

CODEOWNERS được đọc từ base branch của PR; file local chỉ có hiệu lực sau khi được tích hợp vào base. Một người có thể sở hữu module mình viết, nên yêu cầu approval vẫn phải là thành viên khác và cần reviewer thay thế trong bảng nhóm. Không coi CODEOWNERS là thay đổi assignee hoặc thay thế quyền truy cập. [GitHub: code owners](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners)

Trình tự áp dụng một lần:

1. Review các thay đổi hiện tại và tách commit workflow khỏi DATA-01/tài liệu import đang staged. Không stage toàn workspace.
2. Review/merge PR bootstrap DATA-01 + Gitflow vào main theo ngoại lệ ở trên; không tự merge hoặc bỏ qua checks.
3. Admin tạo `develop` từ main mới nhất đã kiểm chứng và đã có workflow/PR template/CODEOWNERS/CI, không từ feature local còn bẩn; không tạo hàng loạt branch. Thay đổi settings không được tự động áp từ file Markdown.
4. Có một CI run thành công trên branch đích rồi cấu hình required check đúng tên, PR review và chống force push.
5. Các thành viên fetch develop và tạo branch task tiếp theo từ đó. Ngoại lệ bootstrap kết thúc khi develop đã tồn tại và các branch dài hạn đã được thiết lập.

## Giải quyết conflict và khôi phục lỗi

- Author PR chịu trách nhiệm phối hợp owner các file conflict; đọc cả hai thay đổi, không chọn toàn bộ “ours/theirs” máy móc.
- Với `.ipynb`, ưu tiên phối hợp để một người chỉnh notebook tại một thời điểm; giữ logic trong `src` để giảm conflict. Kiểm tra JSON và chạy lại cell bị ảnh hưởng sau merge.
- Nếu merge nhầm vào branch đang làm và chưa hoàn tất, xem `git status`; `git merge --abort` chỉ dùng khi hiểu các thay đổi trước merge đã được bảo vệ.
- Nếu commit đã lên branch chung gây lỗi, tạo revert có review thay vì reset/force push. Nếu lỗi trên main, theo hotfix ở trên.
- Không pull/switch branch khi đang train trong cùng checkout: run phải bám commit bất biến; cập nhật code sau run hoặc dùng checkout riêng.
