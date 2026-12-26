import io
import os
import gradio as gr
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import StandardScaler

# =====================================================================
# 1. PRODUCTION 15-COLUMN ACADEMIC DATASET & ML ENGINE
# =====================================================================

csv_data = """Product_ID,Product_Name,Category,Subcategory,Brand,Material_Composition,Floor_No,Shelf_No,Shelf_Elevation,Longitude,Latitude,Quantity,Demand_Index,Price_INR,Availability_Status
HYPER_ITEM_001,Matte Red Lipstick,Beauty,Lipstick,Lakme,Wax & Pigment Blend,0,Shelf-X1,Top,-7350.123,40.730,85,90,299.99,1
HYPER_ITEM_002,Moisturizing Lipstick,Beauty,Lipstick,Maybelline,Oil & Cream Base,0,Shelf-Y2,Middle,-7350.456,40.731,12,85,150.50,0
HYPER_ITEM_003,Liquid Foundation,Beauty,Makeup,Loreal,Liquid Matte Formula,0,Shelf-Z3,Bottom,-7351.789,40.732,45,75,450.00,1
HYPER_ITEM_004,Waterproof Mascara,Beauty,Makeup,Maybelline,Volumizing Fiber Wax,0,Shelf-X4,Top,-7351.111,40.733,110,65,320.00,1
HYPER_ITEM_005,Levis Denim Jeans,Apparel,Clothes,Levis,100% Cotton Denim,1,Shelf-Y5,Middle,-7398.014,40.715,85,78,1299.00,1
HYPER_ITEM_006,Raymond Men Suit,Apparel,Clothes,Raymond,Premium Wool Blend,1,Shelf-Z6,Top,-7343.344,40.751,15,91,4999.00,1
HYPER_ITEM_007,Zara Summer Dress,Apparel,Clothes,Zara,100% Pure Linen,1,Shelf-X7,Middle,-7369.317,40.718,45,65,1850.00,1
HYPER_ITEM_008,Stainless Steel Kadai,Kitchenware,Cookware,Hawkins,Grade 304 Stainless Steel,0,Shelf-Y8,Bottom,-7384.757,40.752,40,30,850.00,1
HYPER_ITEM_009,Teflon Non-Stick Pan,Kitchenware,Cookware,Prestige,Aluminium PTFE Coated,0,Shelf-Z9,Middle,-7333.177,40.729,3,75,1100.00,0
HYPER_ITEM_010,Amul Butter 500g,Groceries,Dairy,Amul,Dairy Fat / Milk Solids,0,Shelf-X10,Bottom,-7371.189,40.743,120,95,250.00,1
HYPER_ITEM_011,Mother Dairy Milk 1L,Groceries,Dairy,Mother Dairy,Pasteurized Toned Milk,0,Shelf-Y1,Middle,-7321.849,40.768,14,99,76.00,0
HYPER_ITEM_012,Sony Bravia 55inch TV,Electronics,Appliances,Sony,LED Panel / Composite,0,Shelf-Z2,Middle,-7347.886,40.709,8,40,45000.00,0
HYPER_ITEM_013,Hydrating Serum,Beauty,Skincare,Loreal,Hyaluronic Acid Base,0,Shelf-X3,Top,-7350.200,40.735,60,82,650.00,1
HYPER_ITEM_014,Cotton Chinos,Apparel,Clothes,Zara,100% Organic Cotton,1,Shelf-Y4,Bottom,-7398.100,40.710,30,70,1499.00,1
HYPER_ITEM_015,Non-Stick Tawa,Kitchenware,Cookware,Prestige,Anodized Aluminium,0,Shelf-Z5,Middle,-7333.200,40.725,25,60,950.00,1
"""

df_hypermarket = pd.read_csv(io.StringIO(csv_data))

# A. Unsupervised Spatial Vector Partitioning (K-Means)
spatial_features = df_hypermarket[["Longitude", "Latitude", "Floor_No"]]
scaler = StandardScaler()
scaled_features = scaler.fit_transform(spatial_features)

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_hypermarket["Zone_Cluster"] = kmeans.fit_predict(scaled_features)

cluster_to_shelf = {
    0: "Aisle 1 - FMCG & Grocery Hub",
    1: "Aisle 2 - Electronics Zone",
    2: "Aisle 3 - Lifestyle & Apparel Racks",
    3: "Aisle 4 - Beauty Counters & Home",
}
df_hypermarket["Shelf_Location"] = df_hypermarket["Zone_Cluster"].map(cluster_to_shelf)
sil_score = silhouette_score(scaled_features, df_hypermarket["Zone_Cluster"])

# B. Supervised Risk Classification Model (Random Forest)
X = df_hypermarket[["Quantity", "Demand_Index", "Zone_Cluster"]]
y = df_hypermarket["Availability_Status"]

rf_classifier = RandomForestClassifier(random_state=42)
rf_classifier.fit(X, y)
model_accuracy = accuracy_score(y, rf_classifier.predict(X))

def prepare_display_dataframe(df):
    if df.empty:
        return pd.DataFrame(columns=["Product ID", "Product Name", "Category", "Subcategory", "Brand", "Material", "Store Floor", "Shelf No", "Elevation", "Location Mapped", "Stock", "Price (INR)", "Status"])
    display_df = df.copy()
    display_df["Floor_No"] = display_df["Floor_No"].map({1: "1st Floor (Apparel)", 0: "Ground Floor (General Hypermarket)"})
    display_df["Availability_Status"] = display_df["Availability_Status"].map({1: "In Stock Available", 0: "LOW STOCK - RESTOCK"})
    return display_df[["Product_ID", "Product_Name", "Category", "Subcategory", "Brand", "Material_Composition", "Floor_No", "Shelf_No", "Shelf_Elevation", "Shelf_Location", "Quantity", "Price_INR", "Availability_Status"]]

# =====================================================================
# 2. CASCADING NAVIGATION INTERACTION LOGIC
# =====================================================================
def update_subcategories(category):
    if not category or category == "All Categories":
        return gr.update(choices=["All Subcategories"], value="All Subcategories"), gr.update(choices=["All Brands"], value="All Brands")
    filtered_df = df_hypermarket[df_hypermarket["Category"] == category]
    subcats = ["All Subcategories"] + sorted(filtered_df["Subcategory"].dropna().unique().tolist())
    return gr.update(choices=subcats, value="All Subcategories"), gr.update(choices=["All Brands"], value="All Brands")

def update_brands(category, subcategory):
    if not subcategory or subcategory == "All Subcategories":
        if category and category != "All Categories":
            filtered_df = df_hypermarket[df_hypermarket["Category"] == category]
        else:
            filtered_df = df_hypermarket
    else:
        filtered_df = df_hypermarket[(df_hypermarket["Category"] == category) & (df_hypermarket["Subcategory"] == subcategory)]
    brands = ["All Brands"] + sorted(filtered_df["Brand"].dropna().unique().tolist())
    return gr.update(choices=brands, value="All Brands")

def process_hierarchical_search(category, subcategory, brand):
    filtered_df = df_hypermarket.copy()
    if category and category != "All Categories":
        filtered_df = filtered_df[filtered_df["Category"] == category]
    if subcategory and subcategory != "All Subcategories":
        filtered_df = filtered_df[filtered_df["Subcategory"] == subcategory]
    if brand and brand != "All Brands":
        filtered_df = filtered_df[filtered_df["Brand"] == brand]
    metrics_banner = f"📊 Supervised Model Accuracy: {model_accuracy*100:.1f}%   |   Unsupervised Spatial Layout Silhouette Score: {sil_score:.4f}"
    return metrics_banner, prepare_display_dataframe(filtered_df)

# =====================================================================
# 3. GRADIO APP DESIGN INTERFACE
# =====================================================================

categories_list = ["All Categories"] + sorted(df_hypermarket["Category"].unique().tolist())

with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🛒 MAKE MY SEARCH EASY")
    gr.Markdown("### Navigate your hypermarket seamlessly by narrowing down your intent from Departments to Subcategories and Product Brands.")
    metrics_output = gr.Markdown(f"📊 Supervised Model Accuracy: {model_accuracy*100:.1f}%   |   Unsupervised Spatial Layout Silhouette Score: {sil_score:.4f}")
    with gr.Row():
        category_dropdown = gr.Dropdown(choices=categories_list, value="All Categories", label="Select Store Category")
        subcategory_dropdown = gr.Dropdown(choices=["All Subcategories"], value="All Subcategories", label="Filter Sub-Category")
        brand_dropdown = gr.Dropdown(choices=["All Brands"], value="All Brands", label="Select Product Brand")
    search_button = gr.Button("🔍 Run Localized Layout Search", variant="primary")
    results_grid = gr.Dataframe(label="Resolved Multi-Tier Shelf Coordinates & Inventory Footprint")
    category_dropdown.change(update_subcategories, inputs=[category_dropdown], outputs=[subcategory_dropdown, brand_dropdown])
    subcategory_dropdown.change(update_brands, inputs=[category_dropdown, subcategory_dropdown], outputs=[brand_dropdown])
    search_button.click(process_hierarchical_search, inputs=[category_dropdown, subcategory_dropdown, brand_dropdown], outputs=[metrics_output, results_grid])

# Render-compatible launch configuration
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port)
M
