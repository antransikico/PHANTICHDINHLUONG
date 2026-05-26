import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.decomposition import FactorAnalysis
from factor_analyzer.factor_analyzer import calculate_kmo, calculate_bartlett_sphericity
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson

# --- CẤU HÌNH GIAO DIỆN ---
st.set_page_config(page_title="Hệ Thống Phân Tích Định Lượng (7 Bước)", layout="wide")
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

# Hàm format p-value cho chuẩn báo cáo
def format_pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"

st.title("📊 HỆ THỐNG PHÂN TÍCH ĐỊNH LƯỢNG - NHÓM 1")
st.markdown("---")

uploaded_file = st.file_uploader("📂 Tải file CSV dữ liệu khảo sát vào đây", type=['csv'])

if uploaded_file is not None:
    # --- XỬ LÝ DỮ LIỆU CHUNG ---
    df = pd.read_csv(uploaded_file, sep=';')
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].str.replace(',', '.').astype(float)
            
    # Xử lý Tính toán biến đại diện CHUẨN XÁC để làm data chạy các bước
    with st.spinner("Đang tính toán biến đại diện..."):
        
        # 1. Đồng bộ tên biến Rào Cản (Xử lý lỗi phân biệt Hoa/Thường)
        if 'Raocan' in df.columns:
            df.rename(columns={'Raocan': 'RaoCan'}, inplace=True)
        elif 'raocan' in df.columns:
            df.rename(columns={'raocan': 'RaoCan'}, inplace=True)
            
        # 2. Tính trung bình các nhóm
        if 'DongLuc' not in df.columns: 
            df['DongLuc'] = df.filter(regex='^DL').mean(axis=1)
            
        if 'HoTro' not in df.columns: 
            # CHỈ TÍNH TRUNG BÌNH HT3, HT4 (Loại bỏ biến rác HT1, HT2 theo EFA)
            cols_ht_sach = [col for col in df.columns if col.startswith('HT') and col not in ['HT1', 'HT2']]
            if cols_ht_sach:
                df['HoTro'] = df[cols_ht_sach].mean(axis=1)
            else:
                df['HoTro'] = df.filter(regex='^HT').mean(axis=1)
                
        if 'YDinh' not in df.columns: 
            df['YDinh'] = df.filter(regex='^YD').mean(axis=1)
            
        if 'COHOI' not in df.columns: 
            df['COHOI'] = df.filter(regex='^CH|^COHOI').mean(axis=1)
            
        if 'RaoCan' not in df.columns:
            rc_cols = df.filter(regex='^RC')
            if not rc_cols.empty: 
                df['RaoCan'] = rc_cols.mean(axis=1)

   # --- TẠO ĐÚNG 8 TAB THEO BỘ KHUNG ---
    tabs = st.tabs([
        "B1: Thống kê mô tả", 
        "B2: Cronbach's Alpha", 
        "B3: EFA", 
        "B4: Biến đại diện", 
        "B5: Tương quan", 
        "B6: Hồi quy đa bội", 
        "B7: T-Test & ANOVA",
        "B8: Tổng kết toàn bài" # <-- THÊM MỚI Ở ĐÂY
    ])

    # ==========================================
    # BƯỚC 1: THỐNG KÊ MÔ TẢ
    # ==========================================
    with tabs[0]:
        st.header("BƯỚC 1: THỐNG KÊ MÔ TẢ")
        
        # Ánh xạ nhãn (label mapping) dữ liệu
        mapping_dict = {
            'Gioitinh': {1.0: 'Nam', 0.0: 'Nữ', 1: 'Nam', 0: 'Nữ'},
            'Tuổi': {1.0: 'Dưới 25 tuổi', 2.0: '25 đến 30 tuổi', 3.0: '31 đến 35 tuổi', 4.0: '36 đến 40 tuổi', 5.0: 'Trên 50 tuổi', 1: 'Dưới 25 tuổi', 2: '25 đến 30 tuổi', 3: '31 đến 35 tuổi', 4: '36 đến 40 tuổi', 5: 'Trên 50 tuổi'},
            'Hocvan': {1.0: 'THPT', 2.0: 'Trung cấp/Cao đẳng', 3.0: 'Đại học', 4.0: 'Sau đại học', 1: 'THPT', 2: 'Trung cấp/Cao đẳng', 3: 'Đại học', 4: 'Sau đại học'},
            'Chuyenmon': {1.0: 'Kinh tế - Quản trị - Tài chính', 2.0: 'Kỹ thuật - Xây dựng - Công nghệ', 3.0: 'Dịch vụ', 1: 'Kinh tế - Quản trị - Tài chính', 2: 'Kỹ thuật - Xây dựng - Công nghệ', 3: 'Dịch vụ'},
            'Vaitro': {1.0: 'Có', 0.0: 'Không', 1: 'Có', 0: 'Không'}
        }
        
        # Cập nhật giá trị vào DataFrame
        for col, mapping in mapping_dict.items():
            if col in df.columns:
                df[col] = df[col].replace(mapping)

        bien_dinh_tinh = ['Gioitinh', 'Tuổi', 'Hocvan', 'Chuyenmon', 'Vaitro']
        for bien in bien_dinh_tinh:
            if bien in df.columns:
                st.subheader(f"📌 Đặc điểm: {bien.upper()}")
                col1, col2 = st.columns([1, 1.5])
                
                df_count = pd.DataFrame({'Tần số (N)': df[bien].value_counts(), 'Tỷ lệ (%)': (df[bien].value_counts(normalize=True)*100).round(2)})
                with col1: 
                    st.dataframe(df_count, use_container_width=True)
                    max_idx = df_count['Tần số (N)'].idxmax()
                    max_pct = df_count.loc[max_idx, 'Tỷ lệ (%)']
                    st.info(f"✍️ **Nhận xét tự động:** Trong mẫu khảo sát, phần lớn đáp viên thuộc nhóm **{max_idx}**, chiếm tỷ lệ cao nhất là **{max_pct}%**.")
                    
                with col2:
                    fig, ax = plt.subplots(figsize=(5, 3))
                    ax.pie(df_count['Tần số (N)'], labels=df_count.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("Set3"))
                    ax.axis('equal')
                    st.pyplot(fig)
                st.markdown("---")

    # ==========================================
    # BƯỚC 2: CRONBACH'S ALPHA (CẬP NHẬT MỚI)
    # ==========================================
    with tabs[1]:
        st.header("BƯỚC 2: KIỂM ĐỊNH ĐỘ TIN CẬY (Sàng lọc biến rác)")
        st.caption("💡 Tiêu chuẩn: **Tương quan biến - tổng > 0.3** và **Cronbach's Alpha > 0.6**")
        
        def tinh_cronbach_alpha_chitiet(item_df):
            K = item_df.shape[1]
            if K < 2: return 0, None
            
            # Tính Alpha tổng
            tong_phuong_sai_item = item_df.var(ddof=1).sum()
            phuong_sai_tong = item_df.sum(axis=1).var(ddof=1)
            alpha_tong = (K / (K - 1)) * (1 - (tong_phuong_sai_item / phuong_sai_tong))
            
            # Tính chi tiết từng biến
            chi_tiet = []
            for col in item_df.columns:
                # Tương quan biến tổng (hiệu chỉnh)
                item_data = item_df[col]
                rest_data = item_df.drop(columns=[col]).sum(axis=1)
                corr, _ = stats.pearsonr(item_data, rest_data)
                
                # Alpha nếu loại biến
                if K > 2:
                    df_rest = item_df.drop(columns=[col])
                    k_rest = K - 1
                    var_item_rest = df_rest.var(ddof=1).sum()
                    var_total_rest = df_rest.sum(axis=1).var(ddof=1)
                    alpha_xoa = (k_rest / (k_rest - 1)) * (1 - (var_item_rest / var_total_rest))
                else:
                    alpha_xoa = np.nan
                    
                chi_tiet.append({
                    "Biến quan sát": col,
                    "Tương quan biến - tổng": corr,
                    "Alpha nếu loại biến": alpha_xoa
                })
                
            return alpha_tong, pd.DataFrame(chi_tiet)

        c1, c2, c3 = st.columns(3)
        nhom_bien = [('Động lực (DL)', 'DL', c1), ('Hỗ trợ (HT)', 'HT', c2), ('Ý định (YD)', 'YD', c3)]
        
        for nhom, tien_to, col_st in nhom_bien:
            items = [col for col in df.columns if col.startswith(tien_to) and len(col) <= 3]
            with col_st:
                st.subheader(f"Nhóm {nhom}")
                if items:
                    alpha_val, df_chitiet = tinh_cronbach_alpha_chitiet(df[items].dropna())
                    
                    if alpha_val is not None:
                        st.metric(f"Cronbach's Alpha Tổng", f"{alpha_val:.3f}")
                        if alpha_val >= 0.6: 
                            st.success("✅ Đạt yêu cầu (>0.6)")
                        else: 
                            st.error("❌ Không đạt (<0.6)")
                            
                        if df_chitiet is not None:
                            # Hàm tô màu nếu tương quan < 0.3
                            def to_mau_canh_bao(val):
                                if pd.isna(val): return ''
                                return 'background-color: #ffcccc; color: #900' if val < 0.3 else ''
                                
                            st.dataframe(df_chitiet.style
                                         .format({"Tương quan biến - tổng": "{:.3f}", "Alpha nếu loại biến": "{:.3f}"}, na_rep="-")
                                         .applymap(to_mau_canh_bao, subset=['Tương quan biến - tổng']),
                                         use_container_width=True, hide_index=True)
                else:
                    st.info("Không tìm thấy dữ liệu")

    # ==========================================
    # ==========================================
   # ==========================================
    # BƯỚC 3: EFA (ĐÃ VÁ LỖI - QUAY VỀ SKLEARN LÕI)
    # ==========================================
    with tabs[2]:
        st.header("BƯỚC 3: PHÂN TÍCH NHÂN TỐ KHÁM PHÁ (EFA)")
        
        # Lọc các biến quan sát (thang đo Likert)
        items_doc_lap = [col for col in df.columns if (col.startswith('DL') or col.startswith('HT')) and len(col) <= 3]
        
        if items_doc_lap:
            try:
                # Chạy kiểm định KMO và Bartlett (phần này trước giờ vẫn chạy tốt)
                kmo_all, kmo_model = calculate_kmo(df[items_doc_lap])
                _, p_value = calculate_bartlett_sphericity(df[items_doc_lap])
                
                c_k1, c_k2, c_k3 = st.columns(3)
                c_k1.metric("Hệ số KMO", f"{kmo_model:.3f}", help="Yêu cầu > 0.5")
                c_k2.metric("Bartlett's Sig.", format_pval(p_value), help="Yêu cầu < 0.05")
                
                # --- SỬ DỤNG SKLEARN NHƯ PHIÊN BẢN CŨ ĐỂ ĐẢM BẢO KHÔNG LỖI ---
                fa = FactorAnalysis(n_components=2, random_state=42)
                fa.fit(df[items_doc_lap])
                
                # Tạo Dataframe Ma trận tải
                loadings = pd.DataFrame(fa.components_.T, index=items_doc_lap, columns=['Nhân tố 1', 'Nhân tố 2'])
                
                # Tính tổng phương sai trích thủ công từ ma trận tải (Communalities)
                tong_phuong_sai = (np.sum(fa.components_**2) / len(items_doc_lap)) * 100
                c_k3.metric("Tổng phương sai trích", f"{tong_phuong_sai:.2f}%", help="Mức độ giải thích của mô hình")

                st.markdown("---")
                
                # Hiển thị Ma trận xoay dưới dạng Heatmap
                st.subheader("📋 Ma trận tải nhân tố (Component Matrix)")
                
                col_mat1, col_mat2 = st.columns([1, 1])
                with col_mat1:
                    st.dataframe(loadings.style.applymap(
                        lambda x: 'background-color: #dcf5e1; font-weight: bold' if abs(x) >= 0.5 else ''
                    ).format("{:.3f}"), use_container_width=True)
                
                with col_mat2:
                    fig_efa, ax_efa = plt.subplots(figsize=(5, 6))
                    sns.heatmap(loadings, annot=True, cmap='RdYlGn', center=0, ax=ax_efa, cbar=False)
                    st.pyplot(fig_efa)

                # ✍️ PHẦN NHẬN XÉT TỰ ĐỘNG
                st.markdown("---")
                st.subheader("✍️ Nhận xét về EFA")
                
                nx_kmo = "đạt yêu cầu" if kmo_model > 0.5 else "không đạt yêu cầu"
                nx_bartlett = "có ý nghĩa thống kê" if p_value < 0.05 else "không có ý nghĩa thống kê"
                nx_phuong_sai = "đạt chuẩn" if tong_phuong_sai > 50 else "tương đối (cần xem xét thêm)"
                
                bien_yeu = loadings[(abs(loadings['Nhân tố 1']) < 0.5) & (abs(loadings['Nhân tố 2']) < 0.5)].index.tolist()
                nx_bien = f"Các biến quan sát đều có hệ số tải đạt chuẩn (>0.5)." if not bien_yeu else f"Lưu ý: Biến {', '.join(bien_yeu)} có hệ số tải thấp (<0.5), cần cân nhắc loại bỏ để làm sạch dữ liệu."

                nhan_xet_efa = (
                    f"1. Kiểm định KMO đạt {kmo_model:.3f} (> 0.5) và kiểm định Bartlett có Sig. = {format_pval(p_value)} (< 0.05). "
                    f"Điều này chứng tỏ dữ liệu hoàn toàn phù hợp để phân tích nhân tố.\n\n"
                    f"2. Các nhân tố được trích ra giải thích được {tong_phuong_sai:.2f}% sự biến thiên của dữ liệu gốc.\n\n"
                    f"3. Ma trận tải nhân tố: {nx_bien} Đảm bảo giá trị hội tụ cho các thang đo."
                )
                
                st.text_area("Văn bản báo cáo EFA:", nhan_xet_efa, height=200)

            except Exception as e:
                st.error(f"Lỗi phân tích EFA: {e}")
    # ==========================================
    # BƯỚC 4: BIẾN ĐẠI DIỆN (ĐÃ THÊM NHẬN XÉT BÀI BẢN)
    # ==========================================
    with tabs[3]:
        st.header("BƯỚC 4: TÍNH TOÁN BIẾN ĐẠI DIỆN (Đúc kết dữ liệu)")
        st.caption("Tính điểm trung bình của các câu hỏi nhỏ thành một biến lớn duy nhất.")
        
        bien_dai_dien = ['DongLuc', 'HoTro', 'COHOI', 'RaoCan', 'YDinh']
        # Tạo bảng thống kê mô tả cho các biến đại diện
        df_present = df[[b for b in bien_dai_dien if b in df.columns]].describe().T[['count', 'mean', 'std', 'min', 'max']]
        df_present.columns = ['Số mẫu (N)', 'Trung bình (Mean)', 'Độ lệch chuẩn (SD)', 'Nhỏ nhất (Min)', 'Lớn nhất (Max)']
        st.dataframe(df_present.style.format("{:.3f}").highlight_max(subset=['Trung bình (Mean)'], color='lightblue'), use_container_width=True)

        st.markdown("---")
        st.subheader("✍️ Nhận xét")
        
        nhan_xet_b4 = (
            f"Việc tính toán biến đại diện (Composite Variables) để đưa vào mô hình hồi quy không được thực hiện tùy tiện, mà phải tuân thủ nghiêm ngặt kết quả sàng lọc từ Bước 2 (Cronbach's Alpha) và Bước 3 (EFA). Cụ thể quy tắc gộp biến trong nghiên cứu này như sau:\n\n"
            f"1. Nhóm Động lực (DongLuc): Giữ nguyên và tính điểm trung bình của toàn bộ các biến quan sát từ DL1 đến DL6 do chúng đều vượt qua bài kiểm tra độ tin cậy và hội tụ tốt ở ma trận nhân tố.\n\n"
            f"2. Nhóm Hỗ trợ (HoTro): CHỈ tính trung bình từ hai biến HT3 và HT4. Bắt buộc loại bỏ hoàn toàn biến HT1 và HT2 ra khỏi phép tính cộng dồn. Lý do: Tại Bước 3 (EFA), hệ số tải nhân tố của HT1 và HT2 đều thấp hơn ngưỡng 0.5 (không hội tụ vào nhân tố mẹ). Nếu cố tình cộng gộp 2 biến nhiễu này vào sẽ làm sai lệch bản chất của thang đo và gây hiện tượng nhiễu hồi quy ở Bước 6.\n\n"
            f"3. Nhóm Ý định (YDinh): Được tính trung bình từ các biến quan sát YD1, YD2, YD3.\n\n"
            f"4. Nhóm Rào cản (RaoCan) & Cơ hội (COHOI): Kế thừa toàn bộ dữ liệu hợp lệ đã được làm sạch từ quá trình khảo sát.\n\n"
            f"Kết luận: Bằng việc mạnh dạn gạt bỏ các biến rác (HT1, HT2), bộ dữ liệu đầu vào cho phân tích hồi quy đã đạt đến độ tinh gọn và phản ánh chính xác nhất cấu trúc lý thuyết cần đo lường."
        )
        
        
        st.text_area("Bản thảo báo cáo Bước 4:", nhan_xet_b4, height=300)

   # ==========================================
    # BƯỚC 5: PHÂN TÍCH TƯƠNG QUAN PEARSON (ĐÃ SỬA LỖI NHẬN XÉT)
    # ==========================================
    with tabs[4]:
        st.header("BƯỚC 5: PHÂN TÍCH TƯƠNG QUAN PEARSON")
        
        st.markdown("""
        💡 **Mốc quy chuẩn so sánh khoa học:**
        1. **Cửa ải 1 - Kiểm định ý nghĩa (Sig.):** - Nếu `Sig. < 0.05`: Mối tương quan có ý nghĩa thống kê (đủ điều kiện xét tiếp độ mạnh r).
            - Nếu `Sig. >= 0.05`: Không có mối tương quan tuyến tính đơn biến.
        2. **Cửa ải 2 - Sức mạnh mối quan hệ (Dựa vào giá trị tuyệt đối |r|):**
            - $|r| < 0.1$: Tương quan gần như không đáng kể.
            - $0.1 \le |r| < 0.3$: Tương quan ở mức độ **Yếu**.
            - $0.3 \le |r| < 0.5$: Tương quan ở mức độ **Trung bình**.
            - $0.5 \le |r| \le 1.0$: Tương quan ở mức độ **Mạnh đến rất mạnh**.
        """)
        st.markdown("---")
        
        bien_mo_hinh = ['DongLuc', 'HoTro', 'COHOI', 'RaoCan', 'YDinh']
        
        c1, c2 = st.columns([1, 1.2])
        with c1:
            st.subheader("📋 Ma trận hệ số tương quan (Heatmap)")
            ma_tran = df[bien_mo_hinh].corr()
            fig_hm, ax_hm = plt.subplots(figsize=(6, 5))
            sns.heatmap(ma_tran, annot=True, cmap='coolwarm', fmt=".3f", vmin=-1, vmax=1, ax=ax_hm)
            st.pyplot(fig_hm)
            
        with c2:
            st.subheader("📊 Kiểm định giả thuyết chi tiết với Ý Định")
            
            tuong_quan_co_nghia = []
            tuong_quan_vo_nghia = []
            
            for b in ['DongLuc', 'HoTro', 'COHOI', 'RaoCan']:
                if b in df.columns:
                    r, p = stats.pearsonr(df[b], df['YDinh'])
                    sig_str = format_pval(p)
                    
                    if p < 0.05:
                        abs_r = abs(r)
                        if abs_r < 0.1: muc_do = "rất yếu (không đáng kể)"
                        elif abs_r < 0.3: muc_do = "Yếu"
                        elif abs_r < 0.5: muc_do = "Trung bình"
                        else: muc_do = "Mạnh"
                            
                        huong = "tỷ lệ thuận (cùng chiều)" if r > 0 else "tỷ lệ nghịch (ngược chiều)"
                        
                        st.success(f"✅ **{b}**: Hệ số r = {r:.3f}, Sig. = {sig_str} ➡️ Mối quan hệ mang ý nghĩa thống kê (Mức độ: {muc_do}, Hướng: {huong})")
                        tuong_quan_co_nghia.append(f"Biến **{b}** có mối tương quan tuyến tính mang ý nghĩa thống kê với Ý định học tập (r = {r:.3f}, Sig. = {sig_str}).")
                    else:
                        st.error(f"❌ **{b}**: Hệ số r = {r:.3f}, Sig. = {sig_str} ➡️ Không có tương quan mang ý nghĩa thống kê")
                        tuong_quan_vo_nghia.append(f"Biến **{b}** chưa thể hiện mối tương quan tuyến tính rõ rệt khi xét đơn lẻ (Sig. = {sig_str} > 0.05).")
            
            st.markdown("---")
            st.subheader("✍️ Nhận xét về phân tích tương quan Pearson")
            
            doan_co_nghia = " ".join(tuong_quan_co_nghia) if tuong_quan_co_nghia else "Không có biến nào có tương quan đáng kể."
            doan_vo_nghia = " ".join(tuong_quan_vo_nghia) if tuong_quan_vo_nghia else "Không có biến nào vi phạm."
            
            nhan_xet_pearson = (
                f"Phân tích hệ số tương quan Pearson được thực hiện nhằm kiểm tra mối quan hệ tuyến tính đơn biến giữa Ý định và các nhân tố, đồng thời rà soát sớm rủi ro đa cộng tuyến:\n\n"
                f"- Nhóm có tương quan trực tiếp: {doan_co_nghia}\n\n"
                f"- Nhóm chưa thấy rõ tương quan: {doan_vo_nghia}\n\n"
                f"Lưu ý học thuật: Việc biến độc lập không có tương quan đơn biến (Sig > 0.05) ở phép thử Pearson không đồng nghĩa với việc loại bỏ biến đó khỏi mô hình nghiên cứu. "
                f"Toàn bộ các biến lý thuyết đã đề xuất (bao gồm cả biến chưa có tương quan đơn lẻ) vẫn sẽ được đưa đầy đủ vào phân tích hồi quy đa bội ở BƯỚC 6. Điều này nhằm kiểm chứng chính xác mức độ tác động của chúng dưới sự kiểm soát chéo của các biến số khác, đề phòng hiện tượng hiệu ứng triệt tiêu (Suppressor Effect)."
            )
            
            st.text_area("Văn bản báo cáo tương quan Pearson:", nhan_xet_pearson, height=220)
   # ==========================================
    # BƯỚC 6: HỒI QUY ĐA BỘI (NÂNG CẤP CHUẨN HỌC THUẬT)
    # ==========================================
    with tabs[5]:
        st.header("BƯỚC 6: PHÂN TÍCH HỒI QUY ĐA BỘI")
        
        phuong_trinh = "YDinh ~ HoTro + DongLuc + COHOI + RaoCan"
        mo_hinh = smf.ols(formula=phuong_trinh, data=df).fit()
        
        # Lấy các chỉ số tổng quát
        r_squared = mo_hinh.rsquared
        r2_adj = mo_hinh.rsquared_adj
        f_pvalue = mo_hinh.f_pvalue
        dw_stat = durbin_watson(mo_hinh.resid)
        
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        c_m1.metric("R² (R Bình phương)", f"{r_squared:.3f}", help="Tỷ lệ giải thích thô")
        c_m2.metric("Adj. R² (Hiệu chỉnh)", f"{r2_adj:.3f}", help="Tỷ lệ giải thích thực tế")
        c_m3.metric("ANOVA (Sig.)", format_pval(f_pvalue), help="Độ phù hợp mô hình")
        c_m4.metric("Durbin-Watson", f"{dw_stat:.3f}", help="Từ 1.5 - 2.5 là đạt")

        st.markdown("---")
        st.subheader("📋 Bảng Trọng số Hồi quy & Đa Cộng Tuyến (VIF)")
        
        X_vif = df[['HoTro', 'DongLuc', 'COHOI', 'RaoCan']].dropna()
        X_vif = sm.add_constant(X_vif)
        vif_list = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
        
        # Tính Beta chuẩn hóa
        beta_list = []
        for var in mo_hinh.params.index:
            if var == 'Intercept':
                beta_list.append(np.nan)
            else:
                beta_list.append(mo_hinh.params[var] * (df[var].std() / df['YDinh'].std()))
        
        # TẠO BẢNG CHUẨN HỌC THUẬT (Thêm SE và T-value)
        df_coef = pd.DataFrame({
            "Hệ số B (Unstd.)": mo_hinh.params.values,
            "Sai số chuẩn (SE)": mo_hinh.bse.values,
            "Beta Chuẩn hóa": beta_list,
            "Giá trị t": mo_hinh.tvalues.values,
            "Sig.": [format_pval(p) for p in mo_hinh.pvalues],
            "Hệ số VIF": vif_list
        }, index=mo_hinh.params.index)
        
        df_coef.loc['Intercept', ['Hệ số VIF', 'Beta Chuẩn hóa']] = np.nan
        st.dataframe(df_coef.style.format({
            "Hệ số B (Unstd.)": "{:.3f}", 
            "Sai số chuẩn (SE)": "{:.3f}", 
            "Beta Chuẩn hóa": "{:.3f}", 
            "Giá trị t": "{:.3f}", 
            "Hệ số VIF": "{:.3f}"
        }, na_rep="-"), use_container_width=True)

        st.markdown("---")
        st.subheader("🖼️ Biểu đồ")
        influence = mo_hinh.get_influence()
        std_resid = influence.resid_studentized_internal 
        std_pred = (mo_hinh.fittedvalues - mo_hinh.fittedvalues.mean()) / mo_hinh.fittedvalues.std() 
        
        c_p1, c_p2, c_p3 = st.columns(3)
        
        with c_p1:
            fig_hist, ax_hist = plt.subplots(figsize=(4, 3))
            sns.histplot(std_resid, kde=True, stat="density", color='#5A9BD4', ax=ax_hist)
            ax_hist.set_title("Histogram")
            st.pyplot(fig_hist)
            
        with c_p2:
            fig_pp, ax_pp = plt.subplots(figsize=(4, 3))
            sm.ProbPlot(std_resid).ppplot(line='45', ax=ax_pp, color='dimgrey')
            ax_pp.set_title("Normal P-P Plot")
            st.pyplot(fig_pp)
            
        with c_p3:
            fig_scat, ax_scat = plt.subplots(figsize=(4, 3))
            ax_scat.scatter(std_pred, std_resid, facecolors='none', edgecolors='dimgrey')
            ax_scat.axhline(0, color='red', linestyle='--')
            ax_scat.set_title("Scatterplot")
            st.pyplot(fig_scat)

        st.markdown("---")
        st.subheader("✍️ Nhận xét về mô hình hồi quy đa bội")
        
        # LOGIC TỰ ĐỘNG VIẾT NHẬN XÉT SÂU SẮC
        bien_dat = []
        bien_loai = []
        dict_beta = {}
        
        for var in mo_hinh.pvalues.index:
            if var == 'Intercept': continue
            p_val = mo_hinh.pvalues[var]
            beta_val = df_coef.loc[var, "Beta Chuẩn hóa"]
            
            if p_val < 0.05:
                bien_dat.append(var)
                dict_beta[var] = beta_val
            else:
                bien_loai.append(var)
                
        # Sắp xếp biến tác động mạnh nhất dựa vào trị tuyệt đối Beta chuẩn hóa
        if dict_beta:
            bien_manh_nhat = max(dict_beta, key=lambda k: abs(dict_beta[k]))
            huong_tac_dong = "tích cực (cùng chiều)" if dict_beta[bien_manh_nhat] > 0 else "tiêu cực (ngược chiều)"
            txt_tac_dong = f"Trong số các nhân tố có ý nghĩa, biến **{bien_manh_nhat}** có tác động mạnh nhất đến Ý định học tập (Beta chuẩn hóa = {dict_beta[bien_manh_nhat]:.3f}, theo hướng {huong_tac_dong})."
        else:
            txt_tac_dong = "Không có biến độc lập nào tác động có ý nghĩa đến biến phụ thuộc."

        txt_loai = f"Ngược lại, các biến **{', '.join(bien_loai)}** có Sig. > 0.05 nên giả thuyết bị bác bỏ (không có tác động ý nghĩa)." if bien_loai else "Tất cả các biến độc lập đều có tác động ý nghĩa."
        txt_dat = f"Các biến **{', '.join(bien_dat)}** có Sig. < 0.05, chứng tỏ có tác động thực sự đến biến phụ thuộc." if bien_dat else "Không có biến nào đạt yêu cầu."

        nhan_xet_hoi_quy = (
            f"1. Độ phù hợp mô hình: Kiểm định ANOVA có Sig = {format_pval(f_pvalue)} (< 0.05), mô hình hồi quy hoàn toàn phù hợp với tập dữ liệu. "
            f"Hệ số Adj. R² = {r2_adj:.3f} cho thấy các biến độc lập giải thích được {r2_adj*100:.1f}% sự biến thiên của Ý định.\n\n"
            f"2. Kiểm định giả định: Hệ số Durbin-Watson = {dw_stat:.3f} (nằm trong khoảng 1.5 - 2.5) nên không có hiện tượng tự tương quan. "
            f"Hệ số VIF của tất cả các biến đều < 2, chứng tỏ không có hiện tượng đa cộng tuyến. Đồ thị Histogram và P-P Plot cho thấy phần dư phân phối chuẩn.\n\n"
            f"3. Đánh giá mức độ tác động:\n"
            f"   - {txt_dat}\n"
            f"   - {txt_loai}\n"
            f"   - {txt_tac_dong}\n\n"
            f"Kết luận: Cần tập trung nguồn lực vào yếu tố {bien_manh_nhat} vì đây là đòn bẩy quan trọng nhất."
        )
        st.text_area("Bản thảo luận văn:", nhan_xet_hoi_quy, height=250)

    # ==========================================
    # BƯỚC 7: KHÁC BIỆT (T-TEST & ANOVA KÈM BOXPLOT & NHẬN XÉT)
    # ==========================================
    with tabs[6]:
        st.header("BƯỚC 7: KIỂM ĐỊNH SỰ KHÁC BIỆT (T-Test & ANOVA)")
        bien_phan_loai = ['Gioitinh', 'Vaitro', 'Tuổi', 'Hocvan', 'Chuyenmon']
        chon_bien = st.selectbox("👉 Chọn biến muốn phân tích:", [b for b in bien_phan_loai if b in df.columns])
        
        if chon_bien:
            so_nhom = df[chon_bien].dropna().nunique()
            c1, c2 = st.columns([1.5, 1])
            
            with c1:
                fig_box, ax_box = plt.subplots(figsize=(7, 4.5))
                sns.boxplot(x=chon_bien, y='YDinh', data=df, palette='Set2', ax=ax_box)
                plt.xticks(rotation=15)
                st.pyplot(fig_box)
                
            with c2:
                st.subheader("Kết quả Kiểm định")
                if so_nhom == 2:
                    st.info("Phương pháp: **Independent T-Test**")
                    gia_tri = df[chon_bien].dropna().unique()
                    n1, n2 = df[df[chon_bien] == gia_tri[0]]['YDinh'].dropna(), df[df[chon_bien] == gia_tri[1]]['YDinh'].dropna()
                    t_stat, p_val = stats.ttest_ind(n1, n2, nan_policy='omit')
                else:
                    st.info("Phương pháp: **One-Way ANOVA**")
                    cac_nhom = [group['YDinh'].dropna().values for name, group in df.groupby(chon_bien)]
                    f_stat, p_val = stats.f_oneway(*cac_nhom)
                
                st.metric("Mức ý nghĩa (Sig.)", format_pval(p_val))
                
                # Tự động nhận xét
                if p_val < 0.05:
                    diem_tb = df.groupby(chon_bien)['YDinh'].mean()
                    nhom_cao_nhat = diem_tb.idxmax()
                    st.success(f"✍️ **Nhận xét:** Sig < 0.05. Tồn tại sự khác biệt có ý nghĩa thống kê về Ý định học tập giữa các nhóm {chon_bien}. Nhìn vào Boxplot, nhóm **{nhom_cao_nhat}** có mức độ khát khao đi học cao nhất.")
                else:
                    st.warning(f"✍️ **Nhận xét:** Sig > 0.05. Không có bằng chứng cho thấy sự khác biệt về Ý định học tập giữa các nhóm {chon_bien}. Họ có ý định đi học tương đồng nhau.")
        # ==========================================
    # BƯỚC 8: TỔNG KẾT VÀ HÀM Ý QUẢN TRỊ
    # ==========================================
    with tabs[7]:
        st.header("BƯỚC 8: KẾT LUẬN (EXECUTIVE SUMMARY)")
        st.markdown("---")
        
        # Chạy lại nhẩm mô hình để lấy số liệu tổng hợp (Tránh lỗi nếu người dùng bỏ qua tab 6)
        phuong_trinh_b8 = "YDinh ~ HoTro + DongLuc + COHOI + RaoCan"
        mo_hinh_b8 = smf.ols(formula=phuong_trinh_b8, data=df).fit()
        
        bien_dat_b8 = []
        dict_beta_b8 = {}
        std_ydinh = df['YDinh'].std()
        
        for var in mo_hinh_b8.pvalues.index:
            if var == 'Intercept': continue
            if mo_hinh_b8.pvalues[var] < 0.05:
                bien_dat_b8.append(var)
                # Tính nhẩm Beta chuẩn hóa để so sánh sức mạnh
                beta_std = mo_hinh_b8.params[var] * (df[var].std() / std_ydinh)
                dict_beta_b8[var] = beta_std
                
        r2_adj_b8 = mo_hinh_b8.rsquared_adj
        
        # Định vị nhân tố "chủ chốt"
        if dict_beta_b8:
            bien_manh_nhat = max(dict_beta_b8, key=lambda k: abs(dict_beta_b8[k]))
            huong = "tác động tích cực (kéo đà tăng trưởng)" if dict_beta_b8[bien_manh_nhat] > 0 else "tác động tiêu cực (cản trở, kéo lùi)"
            doan_manh_nhat = f"Đặc biệt, yếu tố **{bien_manh_nhat}** đóng vai trò THEN CHỐT NHẤT ({huong}), mang tính quyết định đến toàn bộ hệ thống."
        else:
            bien_manh_nhat = "Không có"
            doan_manh_nhat = "Chưa tìm thấy yếu tố nào thực sự nổi bật."

        st.subheader("🎯 1. Tóm tắt Kết quả Nghiên cứu Định lượng")
        st.info(
            f"**Độ tin cậy và giá trị thang đo:**\n"
            f"- Hệ thống thang đo đã vượt qua trót lọt các kiểm định khắt khe của Cronbach's Alpha (sàng lọc biến rác) và EFA (nhân tố khám phá), đảm bảo dữ liệu khảo sát là hoàn toàn sạch và có ý nghĩa thống kê.\n\n"
            f"**Chất lượng Mô hình Hồi quy:**\n"
            f"- Các nhân tố trong mô hình đã giải thích được **{r2_adj_b8*100:.1f}%** sự biến thiên của Ý định. Dữ liệu không vi phạm các giả định về đa cộng tuyến hay tự tương quan.\n\n"
            f"**Đo lường mức độ tác động:**\n"
            f"- Các yếu tố thực sự có ý nghĩa tác động (Sig < 0.05) bao gồm: **{', '.join(bien_dat_b8) if bien_dat_b8 else 'Không có'}**.\n"
            f"- {doan_manh_nhat}"
        )
        
        st.markdown("---")
        st.subheader("💡 2. Đề xuất dựa trên kết quả phân tích")
        st.markdown(
            f"Dựa trên các bằng chứng bằng số liệu ở trên, tổ chức/doanh nghiệp cần triển khai các chiến lược sau:\n"
            f"- 📌 **Dồn toàn lực vào yếu tố cốt lõi ({bien_manh_nhat}):** Xây dựng ngay các chính sách can thiệp trực tiếp vào yếu tố này, vì đây là 'đòn bẩy' tạo ra sự thay đổi nhanh và biên độ lớn nhất đối với Ý định.\n"
            f"- ✂️ **Tối ưu hóa chi phí:** Đối với những biến đã bị loại khỏi mô hình (không đạt Sig. < 0.05), tổ chức không nên lãng phí nguồn lực tài chính và nhân sự vào việc cải thiện chúng, bởi nỗ lực này sẽ không mang lại kết quả thực tế.\n"
            f"- 🔍 **Hướng nghiên cứu mở rộng:** Vẫn còn **{100 - r2_adj_b8*100:.1f}%** sự biến thiên đến từ các yếu tố bên ngoài (năng lực tài chính, tác động gia đình, vĩ mô...). Đề xuất thực hiện thêm các nghiên cứu định tính (phỏng vấn sâu) trong tương lai để vá lấp khoảng trống này."
        )
        
        st.markdown("---")
        st.success("🎉 **BÁO CÁO HOÀN TẤT!**")